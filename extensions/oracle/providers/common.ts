import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { basename, extname } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { isTransientNavigationError } from "../auth.ts";
import { runAgentBrowser, type BrowserSession } from "../browser.ts";
import type { DownloadedArtifact } from "./types.ts";

/** Matches agent-browser's documented AGENT_BROWSER_DEFAULT_TIMEOUT (25s). */
export const DEFAULT_UI_WAIT_MS = 25_000;
/** Provider upload/download ceilings aligned with PROVIDER_SPECS.maxArchiveBytes (ChatGPT 512 MiB -> 10m; Grok 150 MiB -> 5m). */
export const CHATGPT_UPLOAD_TIMEOUT_MS = 600_000;
export const GROK_UPLOAD_TIMEOUT_MS = 300_000;

export interface WaitUntilOptions {
  timeoutMs: number;
  pollMs: number;
  signal?: AbortSignal;
  description: string;
}

/** Delegates simple DOM/UI readiness waits directly to native `agent-browser wait --fn`. */
export async function waitForPageFn(
  session: BrowserSession,
  expression: string,
  options: { signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<void> {
  await runAgentBrowser(["--session", session.sessionName, "wait", "--fn", expression], {
    signal: options.signal,
    timeoutMs: options.timeoutMs ?? DEFAULT_UI_WAIT_MS,
  });
}

/**
 * Multi-phase wait for conditions that must survive cross-origin/route navigation,
 * stream progress updates, or fail fast on explicit provider error banners.
 * Retries only transient navigation/context errors; all other errors fail immediately.
 */
export async function waitUntil<T>(
  check: () => Promise<T | undefined>,
  options: WaitUntilOptions,
): Promise<T> {
  const deadline = Date.now() + options.timeoutMs;

  while (Date.now() < deadline) {
    if (options.signal?.aborted) {
      throw new Error(`Aborted while waiting for ${options.description}`);
    }
    try {
      const value = await check();
      if (value !== undefined) return value;
    } catch (error) {
      if (options.signal?.aborted) {
        throw new Error(`Aborted while waiting for ${options.description}`);
      }
      if (!isTransientNavigationError(error)) {
        throw error;
      }
    }
    await sleep(options.pollMs, undefined, { signal: options.signal });
  }

  throw new Error(`Timed out waiting for ${options.description} after ${Math.round(options.timeoutMs / 1000)}s`);
}

export type ChatGptDialogClass = "none" | "blocked" | "ignored_benign" | "indeterminate";
export type ChatGptSendOutcomeKind = "accepted" | "blocked" | "indeterminate";
export type ChatGptBlockingReason =
  | "context_full"
  | "message_too_long"
  | "challenge"
  | "rate_limit"
  | "service_outage"
  | "error_banner"
  | "dialog";

export interface ChatGptBlockingSignal {
  reason: ChatGptBlockingReason;
  detail: string;
}

export interface ChatGptSendOutcome {
  outcome: ChatGptSendOutcomeKind;
  reason?: string;
  detail?: string;
}

export function sanitizeDiagnosticUrl(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl);
    return `${parsed.origin}${parsed.pathname}`;
  } catch {
    return "invalid-url";
  }
}

export function sanitizeDiagnosticText(rawText: string | undefined, maxLen = 160): string {
  if (!rawText) return "";
  const collapsed = rawText.replace(/\s+/g, " ").trim();
  if (collapsed.length <= maxLen) return collapsed;
  return `${collapsed.slice(0, Math.max(0, maxLen - 3))}...`;
}

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function isServerAssignedChatGptConversationUrl(rawUrl: string): boolean {
  const { conversationId } = extractChatGptConversation(rawUrl);
  if (!conversationId) return false;
  if (/^local/i.test(conversationId) || /^new$/i.test(conversationId)) return false;
  return UUID_RE.test(conversationId);
}

const CHATGPT_AUTH_REQUIRED_RE =
  /log in|sign in to continue|session expired|please sign in|authentication required/i;
const BENIGN_DIALOG_RE =
  /keyboard shortcuts|file preview|preview of |close preview|shortcuts\s*help/i;

export function classifyChatGptDialog(dialogText: string | undefined): ChatGptDialogClass {
  const trimmed = dialogText?.trim() ?? "";
  if (!trimmed) return "none";
  if (
    CHATGPT_CONTEXT_FULL_RE.test(trimmed) ||
    CHATGPT_MESSAGE_TOO_LONG_RE.test(trimmed) ||
    CHALLENGE_RE.test(trimmed) ||
    OUTAGE_RE.test(trimmed) ||
    CHATGPT_AUTH_REQUIRED_RE.test(trimmed)
  ) {
    return "blocked";
  }
  if (BENIGN_DIALOG_RE.test(trimmed)) {
    return "ignored_benign";
  }
  return "indeterminate";
}

export function classifyChatGptBlockingSignal(args: {
  contextFullBanner?: string;
  messageTooLongBanner?: string;
  challengeText?: string;
  rateLimitText?: string;
  serviceOutageText?: string;
  errorBanner?: string;
  dialogClass?: ChatGptDialogClass;
  dialogText?: string;
}): ChatGptBlockingSignal | undefined {
  if (args.contextFullBanner?.trim()) {
    return { reason: "context_full", detail: sanitizeDiagnosticText(args.contextFullBanner) };
  }
  if (args.messageTooLongBanner?.trim()) {
    return { reason: "message_too_long", detail: sanitizeDiagnosticText(args.messageTooLongBanner) };
  }
  if (args.challengeText?.trim()) {
    return { reason: "challenge", detail: sanitizeDiagnosticText(args.challengeText) };
  }
  if (args.rateLimitText?.trim()) {
    return { reason: "rate_limit", detail: sanitizeDiagnosticText(args.rateLimitText) };
  }
  if (args.serviceOutageText?.trim()) {
    return { reason: "service_outage", detail: sanitizeDiagnosticText(args.serviceOutageText) };
  }
  if (args.errorBanner?.trim()) {
    return { reason: "error_banner", detail: sanitizeDiagnosticText(args.errorBanner) };
  }
  if (args.dialogClass === "blocked") {
    return { reason: "dialog", detail: sanitizeDiagnosticText(args.dialogText) };
  }
  return undefined;
}

export function classifyChatGptSendOutcome(args: {
  isFollowUp: boolean;
  preSendUrl: string;
  currentUrl: string;
  baselineIsGenerating: boolean;
  isGenerating: boolean;
  hasNewTurn: boolean;
  contextFullBanner?: string;
  messageTooLongBanner?: string;
  challengeText?: string;
  rateLimitText?: string;
  serviceOutageText?: string;
  errorBanner?: string;
  dialogClass?: ChatGptDialogClass;
  dialogText?: string;
}): ChatGptSendOutcome {
  // 1. Always evaluate explicit blocking/rejection signals before acceptance.
  const blocking = classifyChatGptBlockingSignal(args);
  if (blocking) {
    return { outcome: "blocked", reason: blocking.reason, detail: blocking.detail };
  }

  // 2. Positive acceptance evidence must represent a transition relative to the pre-send baseline.
  // Dialogs (even unknown or benign) and alerts never satisfy acceptance on their own.
  if (!args.baselineIsGenerating && args.isGenerating) {
    return { outcome: "accepted", reason: "generation_started" };
  }
  if (args.hasNewTurn) {
    return { outcome: "accepted", reason: "new_turn" };
  }
  if (
    !args.isFollowUp &&
    sanitizeDiagnosticUrl(args.currentUrl) !== sanitizeDiagnosticUrl(args.preSendUrl) &&
    isServerAssignedChatGptConversationUrl(args.currentUrl)
  ) {
    return { outcome: "accepted", reason: "conversation_url" };
  }

  // 3. Otherwise neither blocked nor accepted yet.
  return { outcome: "indeterminate" };
}

export function isSendAccepted(args: {
  isFollowUp: boolean;
  preSendUrl: string;
  currentUrl: string;
  isGenerating: boolean;
  hasNewTurn: boolean;
}): boolean {
  if (args.isGenerating || args.hasNewTurn) return true;
  if (args.isFollowUp) return false;
  return args.currentUrl !== args.preSendUrl && /\/c\//.test(args.currentUrl);
}

export function isTurnComplete(args: {
  isGenerating: boolean;
  hasNewTurn: boolean;
  copyReady: boolean;
  latestText: string;
  latestArtifactCount: number;
  errorBanner?: string;
}): boolean {
  return (
    !args.isGenerating &&
    !args.errorBanner &&
    args.hasNewTurn &&
    args.copyReady &&
    (args.latestText.length > 0 || args.latestArtifactCount > 0)
  );
}

/** Page-side function: read sibling markdown blocks without repeating nested wrappers. */
export const READ_TURN_MARKDOWN_JS = String.raw`(container, selector) => {
  if (!container) return "";
  const blocks = Array.from(container.querySelectorAll(selector));
  const topLevel = blocks.filter((block) => !blocks.includes(block.parentElement?.closest(selector)));
  return (topLevel.length ? topLevel : [container])
    .map((block) => (block.innerText || block.textContent || "").trim())
    .filter(Boolean)
    .join("\n\n");
}`;

/**
 * Canonicalizes ChatGPT composer text only for known browser/editor DOM representation differences:
 *   - CRLF / CR -> LF
 *   - NBSP (\u00A0) -> ordinary space (Chromium contenteditable encodes repeated spaces with NBSP)
 *   - Strip zero-width break/BOM characters (\u200B, \uFEFF)
 *   - Collapse consecutive newline runs (including whitespace-only blank lines) to a single "\n",
 *     and strip outer leading/trailing newline boundaries (never leading indentation on the first line).
 * Preserves leading indentation, repeated internal spaces, tabs, non-empty line boundaries, and all
 * other characters.
 *
 * Limitation: ProseMirror renders single newlines as adjacent <p> blocks ("a\n\nb" in innerText)
 * and blank paragraphs as <p><br></p> ("a\n\n\nb"), so exact blank-line counts cannot be verified
 * from innerText alone without false-rejecting valid multiline prompts. Additionally, `innerText`
 * preserves repeated internal ASCII spaces and tabs under ProseMirror's `white-space: pre-wrap` /
 * `break-spaces`, whereas non-`pre-wrap` (`white-space: normal`) elements collapse unescaped
 * internal ASCII space runs in `innerText`.
 */
export const NORMALIZE_CHATGPT_COMPOSER_TEXT_JS = String.raw`(raw) =>
  String(raw || "")
    .replace(/\r\n?/g, "\n")
    .replace(/\u00a0/g, " ")
    .replace(/[\u200b\ufeff]/g, "")
    .replace(/\n(?:[ \t]*\n)+/g, "\n")
    .replace(/^(?:[ \t]*\n)+|(?:\n[ \t]*)+$/g, "")`;

export function normalizeChatGptComposerText(raw: string): string {
  return String(raw || "")
    .replace(/\r\n?/g, "\n")
    .replace(/\u00a0/g, " ")
    .replace(/[\u200b\ufeff]/g, "")
    .replace(/\n(?:[ \t]*\n)+/g, "\n")
    .replace(/^(?:[ \t]*\n)+|(?:\n[ \t]*)+$/g, "");
}

/** Single source of truth for Grok's stop-button matcher (used by both grok.ts page eval and unit tests). */
export const GROK_STOP_LABEL_PATTERN = "^stop$|\\bstop\\s+(?:model\\s+response|generating|response|streaming)\\b";
const GROK_STOP_LABEL_RE = new RegExp(GROK_STOP_LABEL_PATTERN, "i");

export function isGrokStopLabel(label: string): boolean {
  return GROK_STOP_LABEL_RE.test(label.trim());
}

export type PageReadinessState = "ready" | "login_required" | "challenge" | "outage" | "loading";

export const CHATGPT_CHALLENGE_PATTERN =
  "verify you are human|just a moment\\.\\.\\.|checking your browser|cloudflare|security check|human verification|complete the captcha";
const CHALLENGE_RE = new RegExp(CHATGPT_CHALLENGE_PATTERN, "i");
export const CHATGPT_RATE_LIMIT_PATTERN = "too many requests|rate limit exceeded";
export const CHATGPT_SERVICE_OUTAGE_PATTERN =
  "bad gateway|service unavailable|temporarily unavailable|\\b50[234]\\b|we're experiencing exceptionally high demand|at capacity|overloaded";
export const CHATGPT_OUTAGE_PATTERN = `${CHATGPT_SERVICE_OUTAGE_PATTERN}|${CHATGPT_RATE_LIMIT_PATTERN}`;
const OUTAGE_RE = new RegExp(CHATGPT_OUTAGE_PATTERN, "i");
export const CHATGPT_CONTEXT_FULL_PATTERN =
  "context window full|start a new chat with an automatic summary of this conversation|maximum length for this conversation|conversation has reached (?:its|the) maximum length|reached the maximum length";
const CHATGPT_CONTEXT_FULL_RE = new RegExp(CHATGPT_CONTEXT_FULL_PATTERN, "i");
export const CHATGPT_MESSAGE_TOO_LONG_PATTERN =
  "message you submitted was too long|message is too long|prompt is too long|exceeds? (?:the )?(?:maximum )?message length";
const CHATGPT_MESSAGE_TOO_LONG_RE = new RegExp(CHATGPT_MESSAGE_TOO_LONG_PATTERN, "i");
const UPLOAD_ERROR_RE =
  /unable to upload|could not upload|failed upload|upload failed|files\.oaiusercontent\.com|please ensure your network settings allow access to this site|too large|unsupported(?:\s+file)?|file\s+.*failed/i;
const UPLOAD_QUOTA_RE =
  /file upload limit|upload limit|reached (?:your|the) (?:daily |hourly )?(?:file )?upload limit|too many files uploaded|limit for file uploads|upgrade to plus.*upload/i;

export function classifyPageReadiness(info: {
  authenticated: boolean;
  authReason?: string;
  url?: string;
  bodyText: string;
  hasComposer: boolean;
  hasModelButton: boolean;
}): PageReadinessState {
  // Authenticated pages with rendered composer + model controls are live app views, never interstitials.
//  if (info.authenticated && info.hasComposer && info.hasModelButton) return "ready";
  if (info.authenticated && info.hasComposer) return "ready";
  if (CHALLENGE_RE.test(info.bodyText)) return "challenge";
  if (
    info.authReason === "login_required" ||
    (info.authReason === "redirected" && typeof info.url === "string" && /^https?:\/\//i.test(info.url.trim()))
  ) {
    return "login_required";
  }
  if (OUTAGE_RE.test(info.bodyText)) return "outage";
  return "loading";
}

export function detectChatGptContextFullText(candidates: ReadonlyArray<string>): string | undefined {
  for (const raw of candidates) {
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (trimmed && CHATGPT_CONTEXT_FULL_RE.test(trimmed)) return trimmed;
    }
  }
  return undefined;
}

export function detectChatGptMessageTooLongText(candidates: ReadonlyArray<string>): string | undefined {
  for (const raw of candidates) {
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (trimmed && CHATGPT_MESSAGE_TOO_LONG_RE.test(trimmed)) return trimmed;
    }
  }
  return undefined;
}

export function detectUploadErrorText(info: {
  formText: string;
  newAlerts: ReadonlyArray<string>;
}): string | undefined {
  for (const alert of info.newAlerts) {
    const trimmed = alert.trim();
    if (trimmed && UPLOAD_ERROR_RE.test(trimmed)) return trimmed;
  }
  for (const line of info.formText.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (trimmed && UPLOAD_ERROR_RE.test(trimmed)) return trimmed;
  }
  return undefined;
}

export function detectUploadQuotaErrorText(info: {
  formText: string;
  newAlerts: ReadonlyArray<string>;
}): string | undefined {
  for (const alert of info.newAlerts) {
    const trimmed = alert.trim();
    if (trimmed && UPLOAD_QUOTA_RE.test(trimmed)) return trimmed;
  }
  for (const line of info.formText.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (trimmed && UPLOAD_QUOTA_RE.test(trimmed)) return trimmed;
  }
  return undefined;
}

export async function sha256File(filePath: string): Promise<{ bytes: number; sha256: string }> {
  const info = await stat(filePath);
  const hash = createHash("sha256");
  await new Promise<void>((resolve, reject) => {
    const stream = createReadStream(filePath);
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("error", reject);
    stream.on("end", resolve);
  });
  return { bytes: info.size, sha256: hash.digest("hex") };
}

export function sanitizeArtifactName(rawName: string, index: number, usedNames: Set<string>): string {
  const segments = rawName.trim().split(/[\\/]+/).filter(Boolean);
  const lastSegment = segments[segments.length - 1] ?? "";
  const base = basename(lastSegment)
    .replace(/[^A-Za-z0-9._ -]/g, "_")
    .replace(/^\.+/, "")
    .trim();
  const initial = base || `artifact-${index + 1}.bin`;
  if (!usedNames.has(initial)) {
    usedNames.add(initial);
    return initial;
  }
  const ext = extname(initial);
  const stem = ext ? initial.slice(0, -ext.length) : initial;
  let suffix = 2;
  while (usedNames.has(`${stem}-${suffix}${ext}`)) suffix += 1;
  const unique = `${stem}-${suffix}${ext}`;
  usedNames.add(unique);
  return unique;
}

export function extractChatGptConversation(rawUrl: string): { chatUrl: string; conversationId?: string } {
  try {
    const parsed = new URL(rawUrl);
    const match = parsed.pathname.match(/\/c\/([A-Za-z0-9_-]+)/);
    if (!match) return { chatUrl: parsed.href };
    const conversationId = match[1]!;
    return {
      chatUrl: `${parsed.origin}/c/${conversationId}`,
      conversationId,
    };
  } catch {
    return { chatUrl: rawUrl };
  }
}

export function canonicalizeGrokUrl(rawUrl: string): { chatUrl: string; conversationId?: string } {
  try {
    const parsed = new URL(rawUrl);
    parsed.searchParams.delete("rid");
    const match = parsed.pathname.match(/\/(c|chat)\/([A-Za-z0-9_-]+)/i);
    const prefix = match?.[1]?.toLowerCase();
    const conversationId = match?.[2];
    if (prefix && conversationId) {
      return {
        chatUrl: `${parsed.origin}/${prefix}/${conversationId}`,
        conversationId,
      };
    }
    return { chatUrl: parsed.href };
  } catch {
    return { chatUrl: rawUrl };
  }
}

export async function captureArtifactsOrWarn(
  runCapture: () => Promise<{ artifacts: DownloadedArtifact[]; warnings: string[] }>,
  signal: AbortSignal,
  log: (line: string) => Promise<void>,
): Promise<{ artifacts: DownloadedArtifact[]; warnings: string[] }> {
  try {
    return await runCapture();
  } catch (error) {
    if (signal.aborted) throw error;
    const message = error instanceof Error ? error.message : String(error);
    const warning = `Artifact capture failed (response preserved): ${message}`;
    await log(warning);
    return { artifacts: [], warnings: [warning] };
  }
}
