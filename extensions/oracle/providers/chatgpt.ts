import { existsSync } from "node:fs";
import { mkdir } from "node:fs/promises";
import { basename, join } from "node:path";
import { probeProviderAuthInPage } from "../auth.ts";
import type { BrowserSession } from "../browser.ts";
import type { ChatGptTier } from "../config.ts";
import {
  CHATGPT_CHALLENGE_PATTERN,
  CHATGPT_CONTEXT_FULL_PATTERN,
  CHATGPT_MESSAGE_TOO_LONG_PATTERN,
  CHATGPT_RATE_LIMIT_PATTERN,
  CHATGPT_SERVICE_OUTAGE_PATTERN,
  CHATGPT_UPLOAD_TIMEOUT_MS,
  DEFAULT_UI_WAIT_MS,
  NORMALIZE_CHATGPT_COMPOSER_TEXT_JS,
  READ_TURN_MARKDOWN_JS,
  captureArtifactsOrWarn,
  classifyChatGptBlockingSignal,
  classifyChatGptDialog,
  classifyChatGptSendOutcome,
  classifyPageReadiness,
  detectChatGptContextFullText,
  detectUploadErrorText,
  detectUploadQuotaErrorText,
  extractChatGptConversation,
  isTurnComplete,
  normalizeChatGptComposerText,
  sanitizeArtifactName,
  sanitizeDiagnosticText,
  sanitizeDiagnosticUrl,
  sha256File,
  waitForPageFn,
  waitUntil,
  type ChatGptBlockingSignal,
  type ChatGptDialogClass,
} from "./common.ts";
import type { DownloadedArtifact, ProviderDriver, ProviderRunContext, ProviderRunResult } from "./types.ts";

const CHATGPT_HYDRATION_TIMEOUT_MS = 30_000;
const CHATGPT_HYDRATION_OBSERVE_MS = 2_000;
const CHATGPT_HYDRATION_PATH2_MIN_POLLS = 3;
const CHATGPT_GENERIC_ERROR_PATTERN =
  "something went wrong|reached your|network error|try again|error generating";
const CHATGPT_COMPOSER_SELECTORS = [
  "#prompt-textarea",
  '[aria-label="Ask ChatGPT"]',
  '[aria-label="Chat with ChatGPT"]',
  '[contenteditable="true"][role="textbox"]',
] as const;
const CHATGPT_AUTH_COMPOSER_SELECTOR = [
  ...CHATGPT_COMPOSER_SELECTORS,
  'form [contenteditable="true"]',
].join(", ");

export const CHATGPT_TIER_STEP: Readonly<Record<ChatGptTier, number>> = Object.freeze({
  instant: 0,
  medium: 1,
  high: 2,
  extra_high: 3,
  pro: 4,
});

const CHATGPT_TIER_ANNOUNCEMENT_RE: Readonly<Record<ChatGptTier, RegExp>> = Object.freeze({
  instant: /\binstant\b/i,
  medium: /\b(medium|standard|thinking)\b/i,
  high: /^(?!.*\bextra\s*high\b).*\bhigh\b/is,
  extra_high: /\b(extra\s*high|extended|heavy)\b/i,
  pro: /\bpro\b/i,
});

interface ChatGptBaseline {
  headingCount: number;
  copyCount: number;
  alertCount: number;
  dialogCount: number;
  alertTexts?: string[];
  dialogTexts?: string[];
  isGenerating: boolean;
  lastTurnKey: string;
  contextFullBanner?: string;
}

export interface ChatGptSliderState {
  found: boolean;
  min: number | null;
  max: number | null;
  now: number | null;
  announcement?: string;
}

export function verifyChatGptSliderBounds(state: ChatGptSliderState, tier: ChatGptTier): { min: number; max: number; now: number } {
  if (!state.found) {
    throw new Error(`ChatGPT model power slider not found while selecting tier "${tier}".`);
  }
  if (state.min === null || state.max === null || state.now === null || !Number.isFinite(state.min) || !Number.isFinite(state.max) || !Number.isFinite(state.now)) {
    throw new Error(`ChatGPT model power slider reported missing ARIA numeric bounds while selecting tier "${tier}".`);
  }
  // Reject unknown picker variants (e.g. 3-tier 0..2 or 6-tier 0..5) instead of guessing step numbers.
  if (state.min !== 0 || state.max !== 4) {
    throw new Error(
      `Unsupported ChatGPT power slider range ${state.min}..${state.max} (expected 0..4 for 5-tier picker while selecting "${tier}").`,
    );
  }
  const targetStep = CHATGPT_TIER_STEP[tier];
  if (targetStep < state.min || targetStep > state.max) {
    throw new Error(
      `ChatGPT tier "${tier}" (step ${targetStep}) is unavailable on this account (slider range ${state.min}..${state.max}).`,
    );
  }
  return { min: state.min, max: state.max, now: state.now };
}

export function verifyChatGptSliderSelected(state: ChatGptSliderState, tier: ChatGptTier): void {
  const bounds = verifyChatGptSliderBounds(state, tier);
  const targetStep = CHATGPT_TIER_STEP[tier];
  if (bounds.now !== targetStep) {
    throw new Error(`Failed to select ChatGPT tier "${tier}": slider stayed at step ${bounds.now} (expected ${targetStep}).`);
  }
  const announcement = state.announcement?.trim() ?? "";
  if (!announcement) {
    throw new Error(`ChatGPT tier "${tier}" at step ${targetStep} had no accessible tier announcement.`);
  }
  if (!CHATGPT_TIER_ANNOUNCEMENT_RE[tier].test(announcement)) {
    throw new Error(
      `ChatGPT tier "${tier}" announcement mismatch at step ${targetStep}: got "${announcement}".`,
    );
  }
}

interface ChatGptTurnSnapshot {
  url: string;
  headingCount: number;
  copyCount: number;
  hasTurnKeyIdentity: boolean;
  hasNewTurn: boolean;
  latestHasCopy: boolean;
  isGenerating: boolean;
  latestText: string;
  latestArtifactCount: number;
  errorBanner?: string;
  contextFullBanner?: string;
  messageTooLongBanner?: string;
  challengeText?: string;
  rateLimitText?: string;
  serviceOutageText?: string;
  dialogClass?: ChatGptDialogClass;
  dialogText?: string;
  newAlertCount?: number;
  newDialogCount?: number;
}

interface ChatGptSendDiagnostics {
  url: string;
  hasOwningForm: boolean;
  sendScope: "owning_form" | "composer_container" | "not_found";
  matchedButton: { tag: string; testid: string | null; ariaLabel: string | null } | null;
}

function formatSendDiagnostics(
  diag: ChatGptSendDiagnostics,
  extra?: {
    isGenerating?: boolean;
    hasNewTurn?: boolean;
    newAlertCount?: number;
    newDialogCount?: number;
    dialogClass?: ChatGptDialogClass;
    blockedReason?: string;
  },
): string {
  const btn = diag.matchedButton
    ? `${diag.matchedButton.tag}(testid=${diag.matchedButton.testid ?? "none"},aria=${sanitizeDiagnosticText(diag.matchedButton.ariaLabel ?? "none", 40)})`
    : "none";
  return [
    `url=${sanitizeDiagnosticUrl(diag.url)}`,
    `hasOwningForm=${diag.hasOwningForm}`,
    `sendScope=${diag.sendScope}`,
    `matchedButton=${btn}`,
    `isGenerating=${extra?.isGenerating ?? false}`,
    `hasNewTurn=${extra?.hasNewTurn ?? false}`,
    `newAlertCount=${extra?.newAlertCount ?? 0}`,
    `newDialogCount=${extra?.newDialogCount ?? 0}`,
    `dialogClass=${extra?.dialogClass ?? "none"}`,
    `blockedReason=${extra?.blockedReason ?? "none"}`,
  ].join(" ");
}

const CONVERSATION_CONTAINER_SELECTOR =
  "[data-turn-key], [data-message-author-role], [data-testid^=\"conversation-turn\"], [data-conversation-role], [data-response-body], [data-final-response], article";

const UNRELATED_CHROME_SELECTOR =
  `nav, [data-testid*="sidebar" i], [data-testid*="history-item" i], ${CONVERSATION_CONTAINER_SELECTOR}`;

const CHALLENGE_WIDGET_SELECTOR =
  '#challenge-running, #cf-challenge-running, iframe[src*="challenges.cloudflare.com"], [data-testid*="challenge" i], .cf-turnstile';

function formatChatGptBlockingError(
  blocking: ChatGptBlockingSignal,
  phase: "submission" | "response",
  diag?: string,
): Error {
  const detail = blocking.detail ? `: ${blocking.detail}` : "";
  const suffix = diag ? ` (${diag})` : "";
  switch (blocking.reason) {
    case "context_full":
      return new Error(`ChatGPT conversation context full${detail}${suffix}`);
    case "message_too_long":
      return new Error(`ChatGPT message too long${detail}${suffix}`);
    case "challenge":
      return new Error(`ChatGPT challenge blocked ${phase}${detail}${suffix}`);
    case "rate_limit":
      return new Error(`ChatGPT rate limit blocked ${phase}${detail}${suffix}`);
    case "service_outage":
      return new Error(`ChatGPT service outage blocked ${phase}${detail}${suffix}`);
    case "dialog":
      return new Error(`ChatGPT dialog blocked ${phase}${detail}${suffix}`);
    case "error_banner":
    default:
      return new Error(`ChatGPT error${detail}${suffix}`);
  }
}

const IS_ELEMENT_VISIBLE_JS = `
  const isElementVisible = (el) => {
    if (!(el instanceof HTMLElement)) return false;
    const selfStyle = getComputedStyle(el);
    if (selfStyle.visibility === "hidden" || selfStyle.visibility === "collapse") return false;
    let cur = el;
    while (cur instanceof HTMLElement) {
      const cs = getComputedStyle(cur);
      if (cs.display === "none") return false;
      const opacity = Number.parseFloat(cs.opacity);
      if (Number.isFinite(opacity) && opacity <= 0) return false;
      cur = cur.parentElement;
    }
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };`;

const DIFF_TEXT_LIST_JS = `
  const diffTextList = (current, baseline) => {
    const remaining = new Map();
    for (const item of baseline) {
      remaining.set(item, (remaining.get(item) || 0) + 1);
    }
    const changed = [];
    for (const item of current) {
      const count = remaining.get(item) || 0;
      if (count > 0) {
        remaining.set(item, count - 1);
      } else {
        changed.push(item);
      }
    }
    return changed;
  };`;

const STOP_BUTTON_SELECTOR_JS =
  `'button[data-testid="stop-button"], [data-composer-trailing-controls] button[aria-label="Stop" i], ' + ` +
  `':is(main, form) button:is([aria-label="Stop generating" i], [aria-label="Stop streaming" i])'`;

const FIND_COMPOSER_SCOPE_JS = `
  ${IS_ELEMENT_VISIBLE_JS}
  const LANDMARK_TAGS = new Set(["MAIN", "BODY", "HTML", "NAV", "ASIDE", "HEADER", "FOOTER"]);
  const findComposer = () => {
    for (const sel of ${JSON.stringify(CHATGPT_COMPOSER_SELECTORS)}) {
      const el = document.querySelector(sel);
      if (el) return el;
    }
    return null;
  };
  const resolveComposerScope = (composer) => {
    if (!(composer instanceof HTMLElement)) {
      return { scope: null, hasOwningForm: false, sendScope: "not_found" };
    }
    const owningForm = composer.closest("form");
    if (owningForm instanceof HTMLElement) {
      return { scope: owningForm, hasOwningForm: true, sendScope: "owning_form" };
    }
    let cur = composer.parentElement;
    let chosen = null;
    for (let depth = 0; depth < 4 && cur instanceof HTMLElement; depth += 1) {
      if (LANDMARK_TAGS.has(cur.tagName)) break;
      chosen = cur;
      if (cur.matches('[data-composer], [data-testid*="composer"], [role="region"]')) break;
      if (cur.querySelector('button[data-testid="send-button"], button[aria-label="Send prompt"], button[aria-label="Send"], button[aria-label="Dictate"], button[aria-label="Start Voice"]')) {
        break;
      }
      cur = cur.parentElement;
    }
    return {
      scope: chosen || composer.parentElement,
      hasOwningForm: false,
      sendScope: "composer_container",
    };
  };
  const findScopedSendButton = (scope, hasOwningForm, requireEnabled) => {
    if (!(scope instanceof HTMLElement)) return null;
    const selectors = hasOwningForm
      ? ['button[data-testid="send-button"]', 'button[aria-label="Send prompt"]', 'button[aria-label="Send"]', 'button[type="submit"]']
      : ['button[data-testid="send-button"]', 'button[aria-label="Send prompt"]', 'button[aria-label="Send"]'];
    for (const sel of selectors) {
      const btn = scope.querySelector(sel);
      if (!(btn instanceof HTMLButtonElement)) continue;
      if (!isElementVisible(btn)) continue;
      if (requireEnabled && (btn.disabled || btn.getAttribute("aria-disabled") === "true")) continue;
      return btn;
    }
    return null;
  };
  const describeBtn = (btn) =>
    btn instanceof HTMLElement
      ? {
          tag: btn.tagName,
          testid: btn.getAttribute("data-testid"),
          ariaLabel: (btn.getAttribute("aria-label") || "").slice(0, 40) || null,
        }
      : null;`;

async function waitForComposerReady(
  session: BrowserSession,
  signal: AbortSignal,
  log: (line: string) => Promise<void>,
  mode: "fresh" | "follow-up",
): Promise<void> {
  const modeLabel = mode === "fresh" ? "fresh composer" : "follow-up composer";
  let stablePolls = 0;
  let lastReason = "not_checked";
  await waitUntil<boolean>(
    async () => {
      const state = await session.evalJson<{
        ready: boolean;
        reason: string;
        contextFullBanner?: string;
        messageTooLongBanner?: string;
        challengeText?: string;
        rateLimitText?: string;
        serviceOutageText?: string;
        errorBanner?: string;
        visibleDialogTexts?: string[];
      }>(
        `(() => {
          ${FIND_COMPOSER_SCOPE_JS}
          ${READ_CONTEXT_FULL_NOTICE_JS}
          const contextRe = new RegExp(${JSON.stringify(CHATGPT_CONTEXT_FULL_PATTERN)}, "i");
          const msgTooLongRe = new RegExp(${JSON.stringify(CHATGPT_MESSAGE_TOO_LONG_PATTERN)}, "i");
          const challengeRe = new RegExp(${JSON.stringify(CHATGPT_CHALLENGE_PATTERN)}, "i");
          const rateLimitRe = new RegExp(${JSON.stringify(CHATGPT_RATE_LIMIT_PATTERN)}, "i");
          const serviceOutageRe = new RegExp(${JSON.stringify(CHATGPT_SERVICE_OUTAGE_PATTERN)}, "i");
          const genericErrorRe = new RegExp(${JSON.stringify(CHATGPT_GENERIC_ERROR_PATTERN)}, "i");
          const isInUnrelatedChrome = (el) =>
            Boolean(el.closest(${JSON.stringify(UNRELATED_CHROME_SELECTOR)}));
          const visibleDialogTexts = Array.from(document.querySelectorAll('[role="dialog"], [role="alertdialog"]'))
            .filter((el) => !isInUnrelatedChrome(el) && isElementVisible(el))
            .map((el) => (el.innerText || el.textContent || "").trim())
            .filter(Boolean);
          const errorNoticeTexts = Array.from(
            document.querySelectorAll('[role="alert"], [role="alertdialog"], .text-token-text-error'),
          )
            .filter((el) => !isInUnrelatedChrome(el) && isElementVisible(el))
            .map((el) => (el.innerText || el.textContent || "").trim())
            .filter(Boolean);
          const statusTexts = Array.from(document.querySelectorAll('[role="status"]'))
            .filter((el) => !isInUnrelatedChrome(el) && isElementVisible(el))
            .map((el) => (el.innerText || el.textContent || "").trim())
            .filter(Boolean);
          const patternNoticeTexts = [...errorNoticeTexts, ...statusTexts];
          const contextFullBanner = readContextFullNotice(contextRe) || undefined;
          const messageTooLongBanner = patternNoticeTexts.find((t) => msgTooLongRe.test(t)) || undefined;
          const challengeWidget = Array.from(
            document.querySelectorAll(${JSON.stringify(CHALLENGE_WIDGET_SELECTOR)}),
          ).find((el) => !isInUnrelatedChrome(el) && isElementVisible(el));
          const challengeWidgetText = challengeWidget
            ? ((challengeWidget.innerText || challengeWidget.textContent || "").trim() || "challenge interstitial").slice(0, 160)
            : undefined;
          let challengeText = challengeWidgetText || patternNoticeTexts.find((t) => challengeRe.test(t))?.slice(0, 160);
          let rateLimitText = patternNoticeTexts.find((t) => rateLimitRe.test(t))?.slice(0, 160);
          let serviceOutageText = patternNoticeTexts.find((t) => serviceOutageRe.test(t))?.slice(0, 160);
          const errorBanner = errorNoticeTexts.find((t) => genericErrorRe.test(t))?.slice(0, 160);
          const blockerPayload = {
            contextFullBanner,
            messageTooLongBanner,
            challengeText,
            rateLimitText,
            serviceOutageText,
            errorBanner,
            visibleDialogTexts,
          };
          if (contextFullBanner || messageTooLongBanner || challengeText || rateLimitText || serviceOutageText || errorBanner) {
            return JSON.stringify({ ready: false, reason: "blocked", ...blockerPayload });
          }
          const composer = findComposer();
          if (!(composer instanceof HTMLElement)) {
            const readScopedPageText = () => {
              if (!document.body) return "";
              const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
              let text = "";
              while (walker.nextNode() && text.length < 2000) {
                const node = walker.currentNode;
                const parent = node.parentElement;
                if (!(parent instanceof HTMLElement)) continue;
                if (parent.closest("script, style, noscript, template")) continue;
                if (isInUnrelatedChrome(parent) || !isElementVisible(parent)) continue;
                const chunk = (node.textContent || "").trim();
                if (chunk) text += (text ? " " : "") + chunk;
              }
              return text.slice(0, 2000);
            };
            const pageText = readScopedPageText();
            if (challengeRe.test(pageText)) challengeText = pageText.slice(0, 160);
            if (rateLimitRe.test(pageText)) rateLimitText = pageText.slice(0, 160);
            if (serviceOutageRe.test(pageText)) serviceOutageText = pageText.slice(0, 160);
            return JSON.stringify({
              ready: false,
              reason: "composer_missing",
              ...blockerPayload,
              challengeText,
              rateLimitText,
              serviceOutageText,
            });
          }
          if (!isElementVisible(composer)) {
            return JSON.stringify({ ready: false, reason: "composer_hidden", visibleDialogTexts });
          }
          const disabled =
            (composer instanceof HTMLTextAreaElement && composer.disabled) ||
            composer.getAttribute("aria-disabled") === "true";
          if (disabled) return JSON.stringify({ ready: false, reason: "composer_disabled", visibleDialogTexts });
          const readOnly =
            (composer instanceof HTMLTextAreaElement && composer.readOnly) ||
            composer.getAttribute("aria-readonly") === "true";
          if (readOnly) return JSON.stringify({ ready: false, reason: "composer_readonly", visibleDialogTexts });
          const editable = composer.isContentEditable || composer.tagName === "TEXTAREA";
          if (!editable) return JSON.stringify({ ready: false, reason: "composer_not_editable", visibleDialogTexts });
          if (composer.closest('[inert], [aria-hidden="true"]')) {
            return JSON.stringify({ ready: false, reason: "composer_inert", visibleDialogTexts });
          }
          if (getComputedStyle(composer).pointerEvents === "none") {
            return JSON.stringify({ ready: false, reason: "composer_pointer_none", visibleDialogTexts });
          }
          let rect = composer.getBoundingClientRect();
          const isCenterOutOfViewport = (r) => {
            const x = r.left + r.width / 2;
            const y = r.top + r.height / 2;
            return x < 0 || x >= window.innerWidth || y < 0 || y >= window.innerHeight;
          };
          if (isCenterOutOfViewport(rect)) {
            composer.scrollIntoView({ block: "center", inline: "nearest" });
            rect = composer.getBoundingClientRect();
          }
          if (isCenterOutOfViewport(rect)) {
            return JSON.stringify({ ready: false, reason: "composer_offscreen", visibleDialogTexts });
          }
          const cx = rect.left + rect.width / 2;
          const cy = rect.top + rect.height / 2;
          const hit = document.elementFromPoint(cx, cy);
          if (hit && !composer.contains(hit) && hit !== composer) {
            return JSON.stringify({ ready: false, reason: "composer_obscured", visibleDialogTexts });
          }
          const { scope, hasOwningForm } = resolveComposerScope(composer);
          if (!(scope instanceof HTMLElement)) {
            return JSON.stringify({ ready: false, reason: "composer_scope_missing", visibleDialogTexts });
          }
          if (
            composer.closest('[aria-busy="true"], [data-model-picker-pending="true"]') ||
            scope.closest('[aria-busy="true"], [data-model-picker-pending="true"]')
          ) {
            return JSON.stringify({ ready: false, reason: "composer_busy", visibleDialogTexts });
          }
          const sendBtn = findScopedSendButton(scope, hasOwningForm, false);
          const emptyControls = Array.from(
            scope.querySelectorAll('button[aria-label="Dictate"], button[aria-label="Start Voice"]'),
          ).find((b) => b instanceof HTMLButtonElement && isElementVisible(b) && !b.disabled);
          if (!sendBtn && !emptyControls) {
            return JSON.stringify({ ready: false, reason: "controls_not_ready", visibleDialogTexts });
          }
          if (sendBtn && sendBtn.closest('[aria-busy="true"], [data-model-picker-pending="true"]')) {
            return JSON.stringify({ ready: false, reason: "send_control_busy", visibleDialogTexts });
          }
          return JSON.stringify({ ready: true, reason: "ok", visibleDialogTexts });
        })()`,
        { signal },
      );

      const blockedDialogText = (state.visibleDialogTexts ?? []).find(
        (text) => classifyChatGptDialog(text) === "blocked",
      );
      const blocking = classifyChatGptBlockingSignal({
        contextFullBanner: state.contextFullBanner,
        messageTooLongBanner: state.messageTooLongBanner,
        challengeText: state.challengeText,
        rateLimitText: state.rateLimitText,
        serviceOutageText: state.serviceOutageText,
        errorBanner: state.errorBanner,
        dialogClass: blockedDialogText ? "blocked" : undefined,
        dialogText: blockedDialogText,
      });
      if (blocking) {
        throw formatChatGptBlockingError(blocking, "submission");
      }

      lastReason = state.reason;
      if (state.ready) {
        stablePolls += 1;
        if (stablePolls >= 2) return true;
        return undefined;
      }
      stablePolls = 0;
      return undefined;
    },
    { timeoutMs: DEFAULT_UI_WAIT_MS, pollMs: 500, signal, description: `ChatGPT ${modeLabel} readiness (last=${lastReason})` },
  ).catch((err) => {
    if (err instanceof Error && /^Timed out waiting for ChatGPT (?:fresh|follow-up) composer readiness/.test(err.message)) {
      throw new Error(
        `ChatGPT ${modeLabel} did not become ready within ${Math.round(DEFAULT_UI_WAIT_MS / 1000)}s (last=${lastReason}); prompt was not submitted.`,
      );
    }
    throw err;
  });
  await log(`Verified ${mode} ChatGPT composer readiness.`);
}

const READ_ASSISTANT_TURNS_JS = `
  const headings = Array.from(document.querySelectorAll('h1, h2, h3, h4, h5, h6, [role="heading"]')).filter((el) =>
    /^ChatGPT said:/i.test((el.textContent || "").trim())
  );
  const assistantTurn = (heading) => heading.closest("[data-turn-key], article") || heading.parentElement;
  const copies = new Set(headings.flatMap((heading) =>
    Array.from(assistantTurn(heading)?.querySelectorAll('button[aria-label="Copy"]') || [])
  ));`;

const READ_CONTEXT_FULL_NOTICE_JS = `
  const readContextFullNotice = (contextRe) => {
    const nodes = Array.from(document.querySelectorAll('form aside[role="status"], [role="alert"], [role="alertdialog"], .text-token-text-error'))
      .filter((el) => !el.closest(${JSON.stringify(UNRELATED_CHROME_SELECTOR)}) && isElementVisible(el));
    for (const el of nodes) {
      const line = (el.innerText || el.textContent || "").split(/\\r?\\n/).map((s) => s.trim()).find((s) => contextRe.test(s));
      if (line) return line;
    }
    return "";
  };`;

async function waitForConversationHydration(
  session: BrowserSession,
  signal: AbortSignal,
  log: (line: string) => Promise<void>,
): Promise<void> {
  const readHydrationState = () =>
    session.evalJson<{
      loading: boolean;
      hasTurns: boolean;
      turnSignature?: string;
      contextFullBanner?: string;
      messageTooLongBanner?: string;
      challengeText?: string;
      rateLimitText?: string;
      serviceOutageText?: string;
      errorBanner?: string;
      dialogTexts?: string[];
    }>(
      `(() => {
        ${READ_ASSISTANT_TURNS_JS}
        ${IS_ELEMENT_VISIBLE_JS}
        ${READ_CONTEXT_FULL_NOTICE_JS}
        const contextRe = new RegExp(${JSON.stringify(CHATGPT_CONTEXT_FULL_PATTERN)}, "i");
        const msgTooLongRe = new RegExp(${JSON.stringify(CHATGPT_MESSAGE_TOO_LONG_PATTERN)}, "i");
        const challengeRe = new RegExp(${JSON.stringify(CHATGPT_CHALLENGE_PATTERN)}, "i");
        const rateLimitRe = new RegExp(${JSON.stringify(CHATGPT_RATE_LIMIT_PATTERN)}, "i");
        const serviceOutageRe = new RegExp(${JSON.stringify(CHATGPT_SERVICE_OUTAGE_PATTERN)}, "i");
        const genericErrorRe = new RegExp(${JSON.stringify(CHATGPT_GENERIC_ERROR_PATTERN)}, "i");
        const isInUnrelatedChrome = (el) =>
          Boolean(el.closest(${JSON.stringify(UNRELATED_CHROME_SELECTOR)}));
        const loading = Array.from(document.querySelectorAll('[aria-label="Loading ChatGPT conversation"]'))
          .some((el) => isElementVisible(el));
        const turnNodes = Array.from(
          document.querySelectorAll(
            '[data-turn-key], article[data-testid*="conversation-turn"], [data-message-author-role="assistant"], [data-message-author-role="user"]',
          ),
        );
        const hasTurns = turnNodes.length > 0 || headings.length > 0;
        const lastTurnNode = turnNodes[turnNodes.length - 1];
        const lastHeading = headings[headings.length - 1];
        const lastHeadingTurn = lastHeading ? assistantTurn(lastHeading) : null;
        const lastTurnKey = (lastHeadingTurn?.getAttribute("data-turn-key") || lastTurnNode?.getAttribute("data-turn-key") || "");
        const lastTurnLen = (lastTurnNode?.textContent || "").trim().length;
        const lastHeadingLen = (lastHeadingTurn?.textContent || "").trim().length;
        const turnSignature = hasTurns
          ? [turnNodes.length, headings.length, copies.size, lastTurnKey, lastTurnLen, lastHeadingLen].join(":")
          : "";
        const dialogTexts = Array.from(document.querySelectorAll('[role="dialog"], [role="alertdialog"]'))
          .filter((el) => !isInUnrelatedChrome(el) && isElementVisible(el))
          .map((el) => (el.innerText || el.textContent || "").trim())
          .filter(Boolean);
        const errorNoticeTexts = Array.from(
          document.querySelectorAll('[role="alert"], [role="alertdialog"], .text-token-text-error'),
        )
          .filter((el) => !isInUnrelatedChrome(el) && isElementVisible(el))
          .map((el) => (el.innerText || el.textContent || "").trim())
          .filter(Boolean);
        const statusTexts = Array.from(document.querySelectorAll('[role="status"]'))
          .filter((el) => !isInUnrelatedChrome(el) && isElementVisible(el))
          .map((el) => (el.innerText || el.textContent || "").trim())
          .filter(Boolean);
        const patternNoticeTexts = [...errorNoticeTexts, ...statusTexts];
        const contextFullBanner = readContextFullNotice(contextRe) || undefined;
        const messageTooLongBanner = patternNoticeTexts.find((t) => msgTooLongRe.test(t)) || undefined;
        const challengeWidget = Array.from(
          document.querySelectorAll(${JSON.stringify(CHALLENGE_WIDGET_SELECTOR)}),
        ).find((el) => !isInUnrelatedChrome(el) && isElementVisible(el));
        const challengeWidgetText = challengeWidget
          ? ((challengeWidget.innerText || challengeWidget.textContent || "").trim() || "challenge interstitial").slice(0, 160)
          : undefined;
        const challengeText = challengeWidgetText || patternNoticeTexts.find((t) => challengeRe.test(t))?.slice(0, 160);
        const rateLimitText = patternNoticeTexts.find((t) => rateLimitRe.test(t))?.slice(0, 160);
        const serviceOutageText = patternNoticeTexts.find((t) => serviceOutageRe.test(t))?.slice(0, 160);
        const errorBanner = errorNoticeTexts.find((t) => genericErrorRe.test(t))?.slice(0, 160);
        return JSON.stringify({
          loading,
          hasTurns,
          turnSignature,
          contextFullBanner,
          messageTooLongBanner,
          challengeText,
          rateLimitText,
          serviceOutageText,
          errorBanner,
          dialogTexts,
        });
      })()`,
      { signal },
    );

  let sawLoading = false;
  let postLoadingQuietPolls = 0;
  let postLoadingSignature = "";
  let turnsQuietSince: number | undefined;
  let turnsQuietPolls = 0;
  let turnsQuietSignature = "";
  let lastState: { loading: boolean; hasTurns: boolean } = { loading: false, hasTurns: false };

  try {
    await waitUntil<boolean>(
      async () => {
        const state = await readHydrationState();
        lastState = { loading: state.loading, hasTurns: state.hasTurns };

        // Always fail fast on any applicable Task 1 blocking signal during hydration.
        const blockedDialogText = (state.dialogTexts ?? []).find(
          (text) => classifyChatGptDialog(text) === "blocked",
        );
        const blocking = classifyChatGptBlockingSignal({
          contextFullBanner: state.contextFullBanner,
          messageTooLongBanner: state.messageTooLongBanner,
          challengeText: state.challengeText,
          rateLimitText: state.rateLimitText,
          serviceOutageText: state.serviceOutageText,
          errorBanner: state.errorBanner,
          dialogClass: blockedDialogText ? "blocked" : undefined,
          dialogText: blockedDialogText,
        });
        if (blocking) {
          throw formatChatGptBlockingError(blocking, "submission");
        }

        const turnSignature = state.turnSignature ?? (state.hasTurns ? "present" : "");

        if (state.loading) {
          if (!sawLoading) {
            sawLoading = true;
            await log("Waiting for ChatGPT conversation hydration to finish before baseline capture.");
          }
          postLoadingQuietPolls = 0;
          postLoadingSignature = "";
          turnsQuietSince = undefined;
          turnsQuietPolls = 0;
          turnsQuietSignature = "";
          return undefined;
        }

        // Path 1: Loading indicator was observed and has now disappeared ->
        // require historical turns to be mounted with an unchanged signature across 2 polls.
        if (sawLoading) {
          if (!state.hasTurns) {
            postLoadingQuietPolls = 0;
            postLoadingSignature = "";
            return undefined;
          }
          if (postLoadingQuietPolls === 0 || turnSignature !== postLoadingSignature) {
            postLoadingSignature = turnSignature;
            postLoadingQuietPolls = 1;
            return undefined;
          }
          postLoadingQuietPolls += 1;
          return postLoadingQuietPolls >= 2 ? true : undefined;
        }

        // Path 2: Loading indicator has not been observed ->
        // require mounted turns with an unchanged signature for CHATGPT_HYDRATION_OBSERVE_MS (2s)
        // across at least CHATGPT_HYDRATION_PATH2_MIN_POLLS (3) consecutive polls.
        if (state.hasTurns) {
          const now = Date.now();
          if (turnsQuietSince === undefined || turnSignature !== turnsQuietSignature) {
            turnsQuietSince = now;
            turnsQuietSignature = turnSignature;
            turnsQuietPolls = 1;
            return undefined;
          }
          turnsQuietPolls += 1;
          if (turnsQuietPolls >= CHATGPT_HYDRATION_PATH2_MIN_POLLS && now - turnsQuietSince >= CHATGPT_HYDRATION_OBSERVE_MS) {
            return true;
          }
          return undefined;
        }

        // Neither loading nor turns observed yet (composer alone is never sufficient).
        turnsQuietSince = undefined;
        turnsQuietPolls = 0;
        turnsQuietSignature = "";
        return undefined;
      },
      {
        timeoutMs: CHATGPT_HYDRATION_TIMEOUT_MS,
        pollMs: 500,
        signal,
        description: "ChatGPT conversation hydration",
      },
    );
  } catch (error) {
    if (error instanceof Error && /^Timed out waiting for ChatGPT conversation hydration/.test(error.message)) {
      throw new Error(
        `ChatGPT conversation hydration did not finish within ${Math.round(CHATGPT_HYDRATION_TIMEOUT_MS / 1000)}s (sawLoading=${sawLoading}, loading=${lastState.loading}, hasTurns=${lastState.hasTurns}); prompt was not submitted.`,
      );
    }
    throw error;
  }
}

async function readBaseline(session: BrowserSession, signal: AbortSignal): Promise<ChatGptBaseline> {
  return session.evalJson<ChatGptBaseline>(
    `(() => {
      ${READ_ASSISTANT_TURNS_JS}
      ${IS_ELEMENT_VISIBLE_JS}
      ${READ_CONTEXT_FULL_NOTICE_JS}
      const contextRe = new RegExp(${JSON.stringify(CHATGPT_CONTEXT_FULL_PATTERN)}, "i");
      const msgTooLongRe = new RegExp(${JSON.stringify(CHATGPT_MESSAGE_TOO_LONG_PATTERN)}, "i");
      const challengeRe = new RegExp(${JSON.stringify(CHATGPT_CHALLENGE_PATTERN)}, "i");
      const rateLimitRe = new RegExp(${JSON.stringify(CHATGPT_RATE_LIMIT_PATTERN)}, "i");
      const serviceOutageRe = new RegExp(${JSON.stringify(CHATGPT_SERVICE_OUTAGE_PATTERN)}, "i");
      const genericErrorRe = new RegExp(${JSON.stringify(CHATGPT_GENERIC_ERROR_PATTERN)}, "i");
      const lastHeading = headings[headings.length - 1];
      const lastTurnKey = (lastHeading ? assistantTurn(lastHeading)?.getAttribute("data-turn-key") : "") || "";
      const alertTexts = Array.from(document.querySelectorAll('[role="alert"], [role="alertdialog"], .text-token-text-error'))
        .filter((el) => !el.closest(${JSON.stringify(UNRELATED_CHROME_SELECTOR)}) && isElementVisible(el))
        .map((el) => (el.innerText || el.textContent || "").trim())
        .filter((t) =>
          genericErrorRe.test(t) ||
          msgTooLongRe.test(t) ||
          challengeRe.test(t) ||
          rateLimitRe.test(t) ||
          serviceOutageRe.test(t)
        );
      const stopBtn = Array.from(document.querySelectorAll(${STOP_BUTTON_SELECTOR_JS})).find(
        (btn) => isElementVisible(btn),
      );
      const dialogTexts = Array.from(document.querySelectorAll('[role="dialog"], [role="alertdialog"]'))
        .filter((el) => !el.closest(${JSON.stringify(UNRELATED_CHROME_SELECTOR)}) && isElementVisible(el))
        .map((el) => (el.innerText || el.textContent || "").trim())
        .filter(Boolean);
      const contextFullBanner = readContextFullNotice(contextRe);
      return JSON.stringify({
        headingCount: headings.length,
        copyCount: copies.size,
        alertCount: alertTexts.length,
        dialogCount: dialogTexts.length,
        alertTexts,
        dialogTexts,
        isGenerating: Boolean(stopBtn),
        lastTurnKey,
        contextFullBanner: contextFullBanner || undefined,
      });
    })()`,
    { signal },
  );
}

const SLIDER_SELECTOR = '[data-radix-popper-content-wrapper] [role="slider"]';

const READ_SLIDER_STATE_JS = `(() => {
  const slider = document.querySelector('${SLIDER_SELECTOR}');
  if (!slider) return JSON.stringify({ found: false, min: null, max: null, now: null });
  const parseAttr = (name) => {
    const raw = slider.getAttribute(name);
    if (raw === null || raw.trim() === "") return null;
    const num = Number(raw);
    return Number.isFinite(num) ? num : null;
  };
  const readDescribedBy = (el) =>
    (el?.getAttribute("aria-describedby") || "")
      .split(/\\s+/)
      .filter(Boolean)
      .map((id) => (document.getElementById(id)?.textContent || "").trim())
      .filter(Boolean)
      .join(" ");
  const menuItem = slider.closest('[role="menuitem"]') || document.querySelector('[data-radix-popper-content-wrapper] [role="menuitem"][aria-label="Power"]');
  const parts = [
    (slider.getAttribute("aria-valuetext") || "").trim(),
    readDescribedBy(slider),
    readDescribedBy(menuItem),
    (menuItem?.textContent || "").trim(),
  ].filter(Boolean);
  const announcement = parts.join(" ").trim() || undefined;
  return JSON.stringify({
    found: true,
    min: parseAttr("aria-valuemin"),
    max: parseAttr("aria-valuemax"),
    now: parseAttr("aria-valuenow"),
    announcement,
  });
})()`;

async function selectChatGptTier(
  session: BrowserSession,
  tier: ChatGptTier,
  signal: AbortSignal,
  log: (line: string) => Promise<void>,
): Promise<void> {
  const targetStep = CHATGPT_TIER_STEP[tier];
  const modelBtnSelector = 'button[aria-label="Select ChatGPT model"]';

  await waitForPageFn(
    session,
    `(() => { const b = document.querySelector('button[aria-label="Select ChatGPT model"]'); return Boolean(b && !b.disabled && b.offsetParent !== null); })()`,
    { signal },
  );

  await session.click(modelBtnSelector, { signal });
  await waitForPageFn(
    session,
    `Boolean(document.querySelector('${SLIDER_SELECTOR}'))`,
    { signal },
  );
  let sliderState = await session.evalJson<ChatGptSliderState>(READ_SLIDER_STATE_JS, { signal });

  let bounds: { min: number; max: number; now: number };
  try {
    bounds = verifyChatGptSliderBounds(sliderState, tier);
  } catch (error) {
    await session.press("Escape", { signal }).catch(() => undefined);
    throw error;
  }

  const current = bounds.now;
  if (current !== targetStep) {
    // Focus the Radix slider thumb and step with native Arrow keys so React state updates reliably.
    await session.evalRaw(
      `(() => {
        const slider = document.querySelector('${SLIDER_SELECTOR}');
        if (slider instanceof HTMLElement) slider.focus();
      })()`,
      { signal },
    );

    const key = targetStep > current ? "ArrowRight" : "ArrowLeft";
    const delta = targetStep > current ? 1 : -1;
    const steps = Math.abs(targetStep - current);
    for (let i = 0; i < steps; i += 1) {
      const expected = current + delta * (i + 1);
      await session.press(key, { signal });
      await waitForPageFn(
        session,
        `Number(document.querySelector('${SLIDER_SELECTOR}')?.getAttribute("aria-valuenow")) === ${expected}`,
        { signal },
      ).catch(() => undefined);
    }

    sliderState = await session.evalJson<ChatGptSliderState>(READ_SLIDER_STATE_JS, { signal });
  }

  try {
    verifyChatGptSliderSelected(sliderState, tier);
  } finally {
    await session.press("Escape", { signal }).catch(() => undefined);
    await waitForPageFn(
      session,
      `!document.querySelector('${SLIDER_SELECTOR}')`,
      { signal },
    ).catch(() => undefined);
  }
  await log(`Selected ChatGPT tier=${tier} (power slider step ${targetStep}${sliderState.announcement ? `, "${sliderState.announcement}"` : ""}).`);
}

async function uploadArchive(
  session: BrowserSession,
  archivePath: string,
  signal: AbortSignal,
  log: (line: string) => Promise<void>,
): Promise<void> {
  const filename = basename(archivePath);
  const { selector: inputSelector } = await session.evalJson<{ selector: string }>(
    `(() => {
      if (document.querySelector('input[type="file"][aria-label="Attach files"]')) {
        return JSON.stringify({ selector: 'input[type="file"][aria-label="Attach files"]' });
      }
      if (document.querySelector('input[type="file"]:not([accept])')) {
        return JSON.stringify({ selector: 'input[type="file"]:not([accept])' });
      }
      if (document.querySelector('input[type="file"]')) {
        return JSON.stringify({ selector: 'input[type="file"]' });
      }
      return JSON.stringify({ selector: "" });
    })()`,
    { signal },
  );

  if (!inputSelector) {
    throw new Error("Could not find ChatGPT file upload input on page.");
  }

  await log(`Uploading archive ${filename} via ${inputSelector}`);
  const { alertCount: baselineAlertCount } = await session.evalJson<{ alertCount: number }>(
    `(() => JSON.stringify({ alertCount: document.querySelectorAll('[role="alert"], [role="dialog"]').length }))()`,
    { signal },
  );
  await session.upload(inputSelector, archivePath, { signal, timeoutMs: CHATGPT_UPLOAD_TIMEOUT_MS });

  await waitUntil<boolean>(
    async () => {
      const ready = await session.evalJson<{
        attached: boolean;
        uploading: boolean;
        formText: string;
        newAlerts: string[];
      }>(
        `((name, baseAlerts) => {
          const form = document.querySelector("form") || document.body;
          const removeBtn = Array.from(form.querySelectorAll('button[aria-label^="Remove "]')).find((btn) =>
            (btn.getAttribute("aria-label") || "").includes(name)
          );
          const formText = (form.innerText || form.textContent || "");
          const textHasFile = formText.includes(name);
          const progress = Boolean(form.querySelector('[role="progressbar"], [aria-busy="true"]'));
          const newAlerts = Array.from(document.querySelectorAll('[role="alert"], [role="dialog"]'))
            .slice(baseAlerts)
            .map((el) => (el.textContent || "").trim())
            .filter(Boolean);
          return JSON.stringify({
            attached: Boolean(removeBtn || textHasFile),
            uploading: progress,
            formText,
            newAlerts,
          });
        })(${JSON.stringify(filename)}, ${baselineAlertCount})`,
        { signal },
      );
      const uploadQuotaErr = detectUploadQuotaErrorText({ formText: ready.formText, newAlerts: ready.newAlerts });
      if (uploadQuotaErr) throw new Error(`ChatGPT upload quota reached: ${uploadQuotaErr}`);
      const uploadErr = detectUploadErrorText({ formText: ready.formText, newAlerts: ready.newAlerts });
      if (uploadErr) throw new Error(`ChatGPT rejected archive upload: ${uploadErr}`);
      return ready.attached && !ready.uploading ? true : undefined;
    },
    { timeoutMs: CHATGPT_UPLOAD_TIMEOUT_MS, pollMs: 1_000, signal, description: `ChatGPT archive attachment (${filename})` },
  );
  await log(`Confirmed archive attached: ${filename}`);
}

async function fillAndSendPrompt(
  session: BrowserSession,
  prompt: string,
  signal: AbortSignal,
): Promise<ChatGptSendDiagnostics> {
  const expectedText = normalizeChatGptComposerText(prompt);

  // Use application-recognized input mechanisms only; direct textContent assignment is prohibited.
  const injected = await session.evalJson<{
    ok: boolean;
    reason?: string;
    diagnostics: ChatGptSendDiagnostics;
  }>(
    `((text) => {
      ${FIND_COMPOSER_SCOPE_JS}
      const normalize = ${NORMALIZE_CHATGPT_COMPOSER_TEXT_JS};
      const expectedNorm = normalize(text);
      const readComposerText = (el) =>
        el instanceof HTMLTextAreaElement ? el.value : (el.innerText || "");
      const composer = findComposer();
      if (!(composer instanceof HTMLElement)) {
        return JSON.stringify({
          ok: false,
          reason: "composer_not_found",
          diagnostics: { url: location.href, hasOwningForm: false, sendScope: "not_found", matchedButton: null },
        });
      }
      const { scope, hasOwningForm, sendScope } = resolveComposerScope(composer);
      const preSendEnabledBtn = findScopedSendButton(scope, hasOwningForm, true);
      if (preSendEnabledBtn) {
        return JSON.stringify({
          ok: false,
          reason: "send_already_enabled",
          diagnostics: {
            url: location.href,
            hasOwningForm,
            sendScope,
            matchedButton: describeBtn(preSendEnabledBtn),
          },
        });
      }
      composer.focus();

      if (composer instanceof HTMLTextAreaElement) {
        const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set;
        if (setter) setter.call(composer, text);
        else composer.value = text;
        composer.dispatchEvent(new Event("input", { bubbles: true }));
        composer.dispatchEvent(new Event("change", { bubbles: true }));
      } else {
        const selectAllComposer = () => {
          const sel = window.getSelection();
          if (!sel) return false;
          const range = document.createRange();
          range.selectNodeContents(composer);
          sel.removeAllRanges();
          sel.addRange(range);
          return sel.rangeCount > 0 && composer.contains(sel.anchorNode) && composer.contains(sel.focusNode);
        };
        selectAllComposer();
        try {
          document.execCommand("insertText", false, text);
        } catch {
          // Fall through to inspect actual composer text before deciding on paste fallback.
        }
        const afterInsertNorm = normalize(readComposerText(composer));
        if (afterInsertNorm.trim().length === 0 || afterInsertNorm !== expectedNorm) {
          composer.focus();
          let canPaste = true;
          if (normalize(readComposerText(composer)).trim().length > 0) {
            selectAllComposer();
            try {
              document.execCommand("delete", false);
            } catch {
              // Fall through to verify whether mismatched content was cleared.
            }
            if (normalize(readComposerText(composer)).trim().length > 0) {
              if (!selectAllComposer()) {
                canPaste = false;
              }
            }
          }
          if (canPaste) {
            selectAllComposer();
            try {
              const dt = new DataTransfer();
              dt.setData("text/plain", text);
              const pasteEvt = new ClipboardEvent("paste", { bubbles: true, cancelable: true, clipboardData: dt });
              composer.dispatchEvent(pasteEvt);
            } catch {
              // Paste fallback unavailable; caller fails cleanly below if text was not accepted.
            }
          }
        }
      }

      const actualNorm = normalize(readComposerText(composer));
      const ok = actualNorm.trim().length > 0 && actualNorm === expectedNorm;
      return JSON.stringify({
        ok,
        reason: ok ? undefined : "composer_text_mismatch",
        diagnostics: { url: location.href, hasOwningForm, sendScope, matchedButton: null },
      });
    })(${JSON.stringify(prompt)})`,
    { signal },
  );

  if (!injected.ok) {
    if (injected.reason === "send_already_enabled") {
      throw new Error(
        `ChatGPT Send button was already enabled before prompt insertion; prompt was not submitted. (${formatSendDiagnostics(injected.diagnostics)})`,
      );
    }
    throw new Error(
      `ChatGPT composer did not accept prompt text; Send was not clicked. (${formatSendDiagnostics(injected.diagnostics)})`,
    );
  }

  // Wait for the composer-scoped Send button to become enabled as a consequence of app-recognized input.
  let lastDiag: ChatGptSendDiagnostics = injected.diagnostics;
  const sendTarget = await waitUntil<{ diagnostics: ChatGptSendDiagnostics }>(
    async () => {
      const probe = await session.evalJson<{
        found: boolean;
        textStillPresent: boolean;
        diagnostics: ChatGptSendDiagnostics;
      }>(
        `((expectedNorm) => {
          ${FIND_COMPOSER_SCOPE_JS}
          const normalize = ${NORMALIZE_CHATGPT_COMPOSER_TEXT_JS};
          const readComposerText = (el) =>
            el instanceof HTMLTextAreaElement ? el.value : (el.innerText || "");
          document.querySelectorAll('[data-oracle-send-target="true"]').forEach((el) =>
            el.removeAttribute("data-oracle-send-target")
          );
          const composer = findComposer();
          if (!(composer instanceof HTMLElement)) {
            return JSON.stringify({
              found: false,
              textStillPresent: false,
              diagnostics: { url: location.href, hasOwningForm: false, sendScope: "not_found", matchedButton: null },
            });
          }
          const actualNorm = normalize(readComposerText(composer));
          const textStillPresent = actualNorm.trim().length > 0 && actualNorm === expectedNorm;
          const { scope, hasOwningForm, sendScope } = resolveComposerScope(composer);
          const btn = findScopedSendButton(scope, hasOwningForm, true);
          if (btn && textStillPresent) {
            btn.setAttribute("data-oracle-send-target", "true");
          }
          return JSON.stringify({
            found: Boolean(btn && textStillPresent),
            textStillPresent,
            diagnostics: {
              url: location.href,
              hasOwningForm,
              sendScope,
              matchedButton: describeBtn(btn),
            },
          });
        })(${JSON.stringify(expectedText)})`,
        { signal },
      );
      lastDiag = probe.diagnostics;
      return probe.found ? { diagnostics: probe.diagnostics } : undefined;
    },
    { timeoutMs: DEFAULT_UI_WAIT_MS, pollMs: 250, signal, description: "ChatGPT scoped Send button activation" },
  ).catch((err) => {
    if (err instanceof Error && /^Timed out waiting for ChatGPT scoped Send button activation/.test(err.message)) {
      throw new Error(
        `ChatGPT Send button did not become enabled after prompt insertion; prompt was not submitted. (${formatSendDiagnostics(lastDiag)})`,
      );
    }
    throw err;
  });

  try {
    await session.click('[data-oracle-send-target="true"]', { signal });
  } finally {
    await session
      .evalRaw(`document.querySelectorAll('[data-oracle-send-target="true"]').forEach((el) => el.removeAttribute("data-oracle-send-target"))`, { signal })
      .catch(() => undefined);
  }
  return sendTarget.diagnostics;
}

async function readTurnSnapshot(
  session: BrowserSession,
  baseline: ChatGptBaseline,
  signal: AbortSignal,
): Promise<ChatGptTurnSnapshot> {
  return session.evalJson<ChatGptTurnSnapshot>(
    `((baseHeadings, baseAlerts, baseDialogs, baseLastTurnKey, baseAlertTexts, baseDialogTexts) => {
      ${READ_ASSISTANT_TURNS_JS}
      ${IS_ELEMENT_VISIBLE_JS}
      ${READ_CONTEXT_FULL_NOTICE_JS}
      ${DIFF_TEXT_LIST_JS}
      const stopBtn = Array.from(document.querySelectorAll(${STOP_BUTTON_SELECTOR_JS})).find(
        (btn) => isElementVisible(btn),
      );

      const lastHeading = headings[headings.length - 1];
      const turnRoot = lastHeading ? assistantTurn(lastHeading) : null;
      const lastTurnKey = turnRoot?.getAttribute("data-turn-key") || "";
      const hasTurnKeyIdentity = Boolean(baseLastTurnKey && lastTurnKey);
      const hasNewTurn = hasTurnKeyIdentity
        ? lastTurnKey !== baseLastTurnKey
        : headings.length > baseHeadings;
      const latestHasCopy = Boolean(hasNewTurn && turnRoot?.querySelector('button[aria-label="Copy"]'));

      const contextRe = new RegExp(${JSON.stringify(CHATGPT_CONTEXT_FULL_PATTERN)}, "i");
      const msgTooLongRe = new RegExp(${JSON.stringify(CHATGPT_MESSAGE_TOO_LONG_PATTERN)}, "i");
      const challengeRe = new RegExp(${JSON.stringify(CHATGPT_CHALLENGE_PATTERN)}, "i");
      const rateLimitRe = new RegExp(${JSON.stringify(CHATGPT_RATE_LIMIT_PATTERN)}, "i");
      const serviceOutageRe = new RegExp(${JSON.stringify(CHATGPT_SERVICE_OUTAGE_PATTERN)}, "i");
      let latestText = "";
      let latestArtifactCount = 0;
      let turnErrorBanner = "";
      let contextFullBanner = readContextFullNotice(contextRe);
      let messageTooLongBanner = "";
      let challengeText = "";
      let rateLimitText = "";
      let serviceOutageText = "";
      if (hasNewTurn && lastHeading) {
        const container =
          lastHeading.nextElementSibling ||
          lastHeading.closest("article")?.querySelector('[data-message-author-role="assistant"]') ||
          lastHeading.parentElement;
        latestText = (${READ_TURN_MARKDOWN_JS})(container, ".markdown, .prose");
        if (turnRoot) {
          const artifactNodes = new Set(
            turnRoot.querySelectorAll(
              'button[aria-label^="Open preview of "], a[download], button[aria-label*="Download" i], a[aria-label*="Download" i]',
            ),
          );
          latestArtifactCount = artifactNodes.size;
          const turnAlerts = Array.from(turnRoot.querySelectorAll('[role="alert"], [role="alertdialog"], .text-token-text-error'))
            .filter((el) => isElementVisible(el))
            .map((el) => (el.innerText || el.textContent || "").trim())
            .filter(Boolean);
          for (const turnAlert of turnAlerts) {
            if (!contextFullBanner && contextRe.test(turnAlert)) {
              contextFullBanner = turnAlert;
            } else if (!messageTooLongBanner && msgTooLongRe.test(turnAlert)) {
              messageTooLongBanner = turnAlert;
            } else if (!challengeText && challengeRe.test(turnAlert)) {
              challengeText = turnAlert;
            } else if (!rateLimitText && rateLimitRe.test(turnAlert)) {
              rateLimitText = turnAlert;
            } else if (!serviceOutageText && serviceOutageRe.test(turnAlert)) {
              serviceOutageText = turnAlert;
            } else if (
              !turnErrorBanner &&
              /something went wrong|reached your|network error|try again|error generating|regenerate/i.test(turnAlert)
            ) {
              turnErrorBanner = turnAlert;
            }
          }
        }
      }

      const allDocAlerts = Array.from(document.querySelectorAll('[role="alert"], [role="alertdialog"], .text-token-text-error'))
        .filter((el) => !el.closest(${JSON.stringify(UNRELATED_CHROME_SELECTOR)}) && isElementVisible(el))
        .map((el) => (el.innerText || el.textContent || "").trim())
        .filter((t) =>
          /something went wrong|reached your|network error|try again|error generating/i.test(t) ||
          msgTooLongRe.test(t) ||
          challengeRe.test(t) ||
          rateLimitRe.test(t) ||
          serviceOutageRe.test(t)
        );
      const changedAlertTexts = Array.isArray(baseAlertTexts)
        ? diffTextList(allDocAlerts, baseAlertTexts)
        : allDocAlerts.slice(baseAlerts);
      const newAlertCount = changedAlertTexts.length;
      let errorEl = turnErrorBanner;
      for (const docAlert of changedAlertTexts) {
        if (!challengeText && challengeRe.test(docAlert)) {
          challengeText = docAlert;
        } else if (!rateLimitText && rateLimitRe.test(docAlert)) {
          rateLimitText = docAlert;
        } else if (!serviceOutageText && serviceOutageRe.test(docAlert)) {
          serviceOutageText = docAlert;
        } else if (!messageTooLongBanner && msgTooLongRe.test(docAlert)) {
          messageTooLongBanner = docAlert;
        } else if (!errorEl) {
          errorEl = docAlert;
        }
      }

      if (!challengeText) {
        const challengeWidget = Array.from(
          document.querySelectorAll(${JSON.stringify(CHALLENGE_WIDGET_SELECTOR)}),
        ).find((el) => !el.closest(${JSON.stringify(UNRELATED_CHROME_SELECTOR)}) && isElementVisible(el));
        if (challengeWidget) {
          const widgetText = (challengeWidget.innerText || challengeWidget.textContent || "").trim();
          challengeText = (widgetText || "challenge interstitial").slice(0, 160);
        }
      }

      const visibleDialogTexts = Array.from(document.querySelectorAll('[role="dialog"], [role="alertdialog"]'))
        .filter((el) => !el.closest(${JSON.stringify(UNRELATED_CHROME_SELECTOR)}) && isElementVisible(el))
        .map((el) => (el.innerText || el.textContent || "").trim())
        .filter(Boolean);
      const changedDialogTexts = Array.isArray(baseDialogTexts)
        ? diffTextList(visibleDialogTexts, baseDialogTexts)
        : visibleDialogTexts.slice(baseDialogs);
      const newDialogCount = changedDialogTexts.length;

      return JSON.stringify({
        url: location.href,
        headingCount: headings.length,
        copyCount: copies.size,
        hasTurnKeyIdentity,
        hasNewTurn,
        latestHasCopy,
        isGenerating: Boolean(stopBtn),
        latestText,
        latestArtifactCount,
        errorBanner: errorEl || undefined,
        contextFullBanner: contextFullBanner || undefined,
        messageTooLongBanner: messageTooLongBanner || undefined,
        challengeText: challengeText || undefined,
        rateLimitText: rateLimitText || undefined,
        serviceOutageText: serviceOutageText || undefined,
        dialogText: changedDialogTexts[changedDialogTexts.length - 1] || undefined,
        changedDialogTexts,
        newAlertCount,
        newDialogCount,
      });
    })(${baseline.headingCount}, ${baseline.alertCount}, ${baseline.dialogCount ?? 0}, ${JSON.stringify(baseline.lastTurnKey)}, ${JSON.stringify(baseline.alertTexts ?? null)}, ${JSON.stringify(baseline.dialogTexts ?? null)})`,
    { signal },
  ).then((snap: ChatGptTurnSnapshot & { changedDialogTexts?: string[] }) => {
    const candidates = snap.changedDialogTexts ?? (snap.dialogText ? [snap.dialogText] : []);
    const blockedText = candidates.find((text) => classifyChatGptDialog(text) === "blocked");
    const chosenText = blockedText ?? snap.dialogText;
    const { changedDialogTexts: _ignored, ...rest } = snap;
    return {
      ...rest,
      dialogText: chosenText || undefined,
      dialogClass: classifyChatGptDialog(chosenText),
    };
  });
}

async function downloadArtifacts(
  session: BrowserSession,
  baselineHeadings: number,
  artifactsDir: string,
  signal: AbortSignal,
  log: (line: string) => Promise<void>,
): Promise<{ artifacts: DownloadedArtifact[]; warnings: string[] }> {
  // Scope artifact discovery strictly to the latest assistant turn so user-turn upload cards are excluded.
  const candidates = await session.evalJson<Array<{ index: number; rawName: string; kind: "preview" | "direct" }>>(
    `((baseHeadings) => {
      const headings = Array.from(document.querySelectorAll('h1, h2, h3, h4, h5, h6, [role="heading"]')).filter((el) =>
        /^ChatGPT said:/i.test((el.textContent || "").trim())
      );
      if (headings.length <= baseHeadings) return JSON.stringify([]);
      const lastHeading = headings[headings.length - 1];
      const turnRoot = lastHeading.closest("article") || lastHeading.parentElement;
      if (!turnRoot) return JSON.stringify([]);
      const seen = new Set();
      const items = [];
      const previews = Array.from(turnRoot.querySelectorAll('button[aria-label^="Open preview of "]'));
      for (const btn of previews) {
        const idx = items.length;
        btn.setAttribute("data-oracle-preview-idx", String(idx));
        const wrapper = btn.closest("div") || btn.parentElement;
        const siblingDl = wrapper?.querySelector('button[aria-label="Download file"], a[download]');
        if (siblingDl) seen.add(siblingDl);
        seen.add(btn);
        items.push({
          index: idx,
          kind: "preview",
          rawName: (btn.getAttribute("aria-label") || "").replace(/^Open preview of\\s+/i, "").trim(),
        });
      }
      const directControls = Array.from(
        turnRoot.querySelectorAll('a[download], button[aria-label*="Download" i], a[aria-label*="Download" i]'),
      );
      for (const el of directControls) {
        if (seen.has(el)) continue;
        seen.add(el);
        const idx = items.length;
        el.setAttribute("data-oracle-dl-idx", String(idx));
        const rawName =
          el.getAttribute("download") ||
          (el.getAttribute("aria-label") || "").replace(/^Download\\s*(file)?\\s*/i, "").trim() ||
          (el.textContent || "").trim();
        items.push({ index: idx, kind: "direct", rawName });
      }
      return JSON.stringify(items);
    })(${baselineHeadings})`,
    { signal },
  );

  if (candidates.length === 0) return { artifacts: [], warnings: [] };

  await mkdir(artifactsDir, { recursive: true, mode: 0o700 });
  const usedNames = new Set<string>();
  const artifacts: DownloadedArtifact[] = [];
  const warnings: string[] = [];

  for (let i = 0; i < candidates.length; i += 1) {
    signal.throwIfAborted();
    const candidate = candidates[i]!;
    const safeName = sanitizeArtifactName(candidate.rawName, i, usedNames);
    const destPath = join(artifactsDir, safeName);

    try {
      let finalSelector = candidate.kind === "direct" ? `[data-oracle-dl-idx="${candidate.index}"]` : "";
      if (candidate.kind === "preview") {
        // Tag the target preview button & reveal its sibling Download button so native agent-browser download clicks it cleanly.
        const { selector: dlSelector } = await session.evalJson<{ selector: string }>(
          `((idx) => {
            const preview = document.querySelector('[data-oracle-preview-idx="' + idx + '"]');
            if (!preview) return JSON.stringify({ selector: "" });
            const wrapper = preview.closest("div") || preview.parentElement;
            const dl = wrapper?.querySelector('button[aria-label="Download file"], a[download]');
            if (dl) {
              dl.setAttribute("data-oracle-dl-idx", String(idx));
              return JSON.stringify({ selector: '[data-oracle-dl-idx="' + idx + '"]' });
            }
            return JSON.stringify({ selector: "" });
          })(${candidate.index})`,
          { signal },
        );

        await session.hover(`[data-oracle-preview-idx="${candidate.index}"]`, { signal }).catch(() => undefined);
        if (!dlSelector) {
          await waitForPageFn(
            session,
            `Boolean(document.querySelector('[data-oracle-preview-idx="${candidate.index}"]')?.closest("div")?.querySelector('button[aria-label="Download file"], a[download]'))`,
            { signal },
          ).catch(() => undefined);
        }

        finalSelector =
          dlSelector ||
          (await session.evalJson<{ selector: string }>(
            `((idx) => {
              const preview = document.querySelector('[data-oracle-preview-idx="' + idx + '"]');
              const wrapper = preview?.closest("div") || preview?.parentElement;
              const dl = wrapper?.querySelector('button[aria-label="Download file"], a[download]');
              if (!dl) return JSON.stringify({ selector: "" });
              dl.setAttribute("data-oracle-dl-idx", String(idx));
              return JSON.stringify({ selector: '[data-oracle-dl-idx="' + idx + '"]' });
            })(${candidate.index})`,
            { signal },
          )).selector;
      }

      if (!finalSelector) {
        warnings.push(`Could not locate download button for artifact "${safeName}".`);
        continue;
      }

      await session.download(finalSelector, destPath, { signal, timeoutMs: CHATGPT_UPLOAD_TIMEOUT_MS });
      if (!existsSync(destPath)) {
        warnings.push(`Download command completed without writing "${safeName}".`);
        continue;
      }
      const { bytes, sha256 } = await sha256File(destPath);
      artifacts.push({ name: safeName, path: destPath, bytes, sha256 });
      await log(`Downloaded artifact ${safeName} (${bytes} bytes).`);
    } catch (error) {
      if (signal.aborted) throw error;
      const msg = error instanceof Error ? error.message : String(error);
      warnings.push(`Failed to download artifact "${safeName}": ${msg}`);
    }
  }

  signal.throwIfAborted();
  return { artifacts, warnings };
}

export const chatgptDriver: ProviderDriver = {
  async run(ctx: ProviderRunContext): Promise<ProviderRunResult> {
    const { job, session, prompt, archivePath, artifactsDir, signal, onPhase, onConversation, onArchiveUploaded, log } =
      ctx;
    const rawChatUrl = job.chatUrl?.trim();
    let initialConv: { chatUrl: string; conversationId: string } | undefined;
    if (rawChatUrl) {
      let parsed: URL;
      try {
        parsed = new URL(rawChatUrl);
      } catch {
        throw new Error(
          `Invalid ChatGPT follow-up conversation URL: ${sanitizeDiagnosticUrl(rawChatUrl)}; prompt was not submitted.`,
        );
      }
      const extracted = extractChatGptConversation(rawChatUrl);
      if (
        parsed.protocol !== "https:" ||
        parsed.hostname.toLowerCase() !== "chatgpt.com" ||
        parsed.port !== "" ||
        parsed.username !== "" ||
        parsed.password !== "" ||
        !/^\/c\/([A-Za-z0-9_-]+)\/?$/.test(parsed.pathname) ||
        !extracted.conversationId
      ) {
        throw new Error(
          `Invalid ChatGPT follow-up conversation URL: ${sanitizeDiagnosticUrl(rawChatUrl)}; prompt was not submitted.`,
        );
      }
      initialConv = {
        chatUrl: `https://chatgpt.com/c/${extracted.conversationId}`,
        conversationId: extracted.conversationId,
      };
    }
    const isFollowUp = Boolean(initialConv);
    const targetUrl = isFollowUp ? initialConv!.chatUrl : "https://chatgpt.com/";
    const tier: ChatGptTier = job.tier ?? "pro";

    await onPhase("verifying_auth");
    await log(`Opening ${targetUrl}`);
    await session.open(targetUrl, { signal });

    let retriedOutage = false;
    const auth = await waitUntil(
      async () => {
        const probe = await probeProviderAuthInPage(session, "chatgpt", signal);
        const page = await session.evalJson<{
          url: string;
          bodyText: string;
          hasComposer: boolean;
          hasModelButton: boolean;
          noticeTexts: string[];
        }>(
          `(() => {
            ${IS_ELEMENT_VISIBLE_JS}
            const notices = Array.from(document.querySelectorAll('form aside[role="status"], [role="alert"], [role="alertdialog"], .text-token-text-error'))
              .filter((el) => !el.closest(${JSON.stringify(UNRELATED_CHROME_SELECTOR)}) && isElementVisible(el))
              .map((el) => (el.innerText || el.textContent || "").trim())
              .filter(Boolean);
            return JSON.stringify({
              url: location.href,
              bodyText: (document.body?.innerText || "").slice(0, 2000),
              hasComposer: Boolean(document.querySelector(${JSON.stringify(CHATGPT_AUTH_COMPOSER_SELECTOR)})),
              hasModelButton: Boolean(document.querySelector('button[aria-label="Select ChatGPT model"]')),
              noticeTexts: notices,
            });
          })()`,
          { signal },
        );
        const contextFullErr = probe.authenticated ? detectChatGptContextFullText(page.noticeTexts) : undefined;
        if (contextFullErr) {
          throw new Error(`ChatGPT conversation context full: ${contextFullErr}`);
        }
        const state = classifyPageReadiness({
          authenticated: probe.authenticated,
          authReason: probe.reason,
          url: page.url,
          bodyText: page.bodyText,
          hasComposer: page.hasComposer,
          hasModelButton: page.hasModelButton,
        });
        if (state === "ready") return probe;
        if (state === "login_required") {
          throw new Error("ChatGPT session is not signed in. Run /oracle-auth chatgpt and retry.");
        }
        if (state === "challenge") {
          throw new Error("ChatGPT presented a human verification/Cloudflare challenge. Run /oracle-auth chatgpt to refresh the session.");
        }
        if (state === "outage") {
          if (!retriedOutage) {
            retriedOutage = true;
            await log("Detected transient ChatGPT outage/rate-limit page; reloading once.");
            await session.open(targetUrl, { signal });
            return undefined;
          }
          throw new Error("ChatGPT page reported a transient outage or rate limit after reload.");
        }
        return undefined;
      },
      { timeoutMs: DEFAULT_UI_WAIT_MS, pollMs: 1_000, signal, description: "ChatGPT session readiness" },
    );
    await log(`Verified ChatGPT auth (${auth.accountHint ?? "signed in"}).`);

    // await onPhase("selecting_model");
    // await selectChatGptTier(session, tier, signal, log);

    await onPhase("awaiting_response");
    if (isFollowUp) {
      await waitForConversationHydration(session, signal, log);
    }
    await waitForComposerReady(session, signal, log, isFollowUp ? "follow-up" : "fresh");

    if (archivePath) {
      await onPhase("uploading");
      await uploadArchive(session, archivePath, signal, log);
      await onPhase("awaiting_response");
    }
    const preSendUrl = await session.getUrl({ signal }).catch(() => targetUrl);
    const baseline = await readBaseline(session, signal);
    if (baseline.contextFullBanner) {
      throw new Error(`ChatGPT conversation context full: ${baseline.contextFullBanner}`);
    }
    if (baseline.isGenerating) {
      throw new Error("ChatGPT is already generating a response; prompt was not submitted.");
    }
    const preSendBlockedDialog = (baseline.dialogTexts ?? []).find(
      (text) => classifyChatGptDialog(text) === "blocked",
    );
    if (preSendBlockedDialog) {
      throw new Error(`ChatGPT dialog blocked submission: ${sanitizeDiagnosticText(preSendBlockedDialog)}`);
    }
    const challengeRe = new RegExp(CHATGPT_CHALLENGE_PATTERN, "i");
    const rateLimitRe = new RegExp(CHATGPT_RATE_LIMIT_PATTERN, "i");
    const serviceOutageRe = new RegExp(CHATGPT_SERVICE_OUTAGE_PATTERN, "i");
    const messageTooLongRe = new RegExp(CHATGPT_MESSAGE_TOO_LONG_PATTERN, "i");
    for (const alertText of baseline.alertTexts ?? []) {
      const detail = sanitizeDiagnosticText(alertText);
      if (challengeRe.test(alertText)) {
        throw new Error(`ChatGPT challenge blocked submission: ${detail}`);
      }
      if (rateLimitRe.test(alertText)) {
        throw new Error(`ChatGPT rate limit blocked submission: ${detail}`);
      }
      if (serviceOutageRe.test(alertText)) {
        throw new Error(`ChatGPT service outage blocked submission: ${detail}`);
      }
      if (messageTooLongRe.test(alertText)) {
        throw new Error(`ChatGPT message too long: ${detail}`);
      }
      throw new Error(`ChatGPT error: ${detail}`);
    }
    const sendDiag = await fillAndSendPrompt(session, prompt, signal);
    await log("Prompt submitted to ChatGPT.");

    // Delete local archive only after submission is positively accepted relative to baseline.
    let lastAckDiag = formatSendDiagnostics(sendDiag);
    await waitUntil<boolean>(
      async () => {
        const snap = await readTurnSnapshot(session, baseline, signal);
        const sendOutcome = classifyChatGptSendOutcome({
          isFollowUp,
          preSendUrl,
          currentUrl: snap.url,
          baselineIsGenerating: Boolean(baseline.isGenerating),
          isGenerating: snap.isGenerating,
          hasNewTurn: snap.hasNewTurn,
          contextFullBanner: snap.contextFullBanner,
          messageTooLongBanner: snap.messageTooLongBanner,
          challengeText: snap.challengeText,
          rateLimitText: snap.rateLimitText,
          serviceOutageText: snap.serviceOutageText,
          errorBanner: snap.errorBanner,
          dialogClass: snap.dialogClass,
          dialogText: snap.dialogText,
        });
        lastAckDiag = formatSendDiagnostics(
          { ...sendDiag, url: snap.url },
          {
            isGenerating: snap.isGenerating,
            hasNewTurn: snap.hasNewTurn,
            newAlertCount: snap.newAlertCount,
            newDialogCount: snap.newDialogCount,
            dialogClass: snap.dialogClass,
            blockedReason: sendOutcome.outcome === "blocked" ? sendOutcome.reason : "none",
          },
        );
        if (sendOutcome.outcome === "blocked") {
          const detail = sendOutcome.detail ? `: ${sendOutcome.detail}` : "";
          if (sendOutcome.reason === "context_full") {
            throw new Error(`ChatGPT conversation context full${detail} (${lastAckDiag})`);
          }
          if (sendOutcome.reason === "message_too_long") {
            throw new Error(`ChatGPT message too long${detail} (${lastAckDiag})`);
          }
          if (sendOutcome.reason === "challenge") {
            throw new Error(`ChatGPT challenge blocked submission${detail} (${lastAckDiag})`);
          }
          if (sendOutcome.reason === "rate_limit") {
            throw new Error(`ChatGPT rate limit blocked submission${detail} (${lastAckDiag})`);
          }
          if (sendOutcome.reason === "service_outage") {
            throw new Error(`ChatGPT service outage blocked submission${detail} (${lastAckDiag})`);
          }
          if (sendOutcome.reason === "dialog") {
            throw new Error(`ChatGPT dialog blocked submission${detail} (${lastAckDiag})`);
          }
          throw new Error(`ChatGPT error${detail} (${lastAckDiag})`);
        }
        return sendOutcome.outcome === "accepted" ? true : undefined;
      },
      { timeoutMs: DEFAULT_UI_WAIT_MS, pollMs: 500, signal, description: "ChatGPT prompt submission acknowledgement" },
    ).catch((err) => {
      if (err instanceof Error && /^Timed out waiting for ChatGPT prompt submission acknowledgement/.test(err.message)) {
        throw new Error(
          `ChatGPT prompt submission acknowledgement indeterminate after ${Math.round(DEFAULT_UI_WAIT_MS / 1000)}s (${lastAckDiag})`,
        );
      }
      throw err;
    });
    await onArchiveUploaded();

    let recordedUrl = isFollowUp ? initialConv!.chatUrl : undefined;
    let lastSignature = "";
    let stablePolls = 0;

    const finalSnap = await waitUntil<ChatGptTurnSnapshot>(
      async () => {
        const snap = await readTurnSnapshot(session, baseline, signal);
        const conv = extractChatGptConversation(snap.url);
        if (conv.conversationId && conv.chatUrl !== recordedUrl) {
          recordedUrl = conv.chatUrl;
          await onConversation(conv);
        }

        const blocking = classifyChatGptBlockingSignal({
          contextFullBanner: snap.contextFullBanner,
          messageTooLongBanner: snap.messageTooLongBanner,
          challengeText: snap.challengeText,
          rateLimitText: snap.rateLimitText,
          serviceOutageText: snap.serviceOutageText,
          errorBanner: snap.errorBanner,
          dialogClass: snap.dialogClass,
          dialogText: snap.dialogText,
        });
        const blockingError = blocking ? (blocking.detail || blocking.reason) : undefined;
        if (blocking) {
          const completionDiag = formatSendDiagnostics(
            { ...sendDiag, url: snap.url },
            {
              isGenerating: snap.isGenerating,
              hasNewTurn: snap.hasNewTurn,
              newAlertCount: snap.newAlertCount,
              newDialogCount: snap.newDialogCount,
              dialogClass: snap.dialogClass,
              blockedReason: blocking.reason,
            },
          );
          throw formatChatGptBlockingError(blocking, "response", completionDiag);
        }

        const ready = isTurnComplete({
          isGenerating: snap.isGenerating,
          hasNewTurn: snap.hasNewTurn,
          copyReady: snap.latestHasCopy || (!snap.hasTurnKeyIdentity && snap.copyCount > baseline.copyCount),
          latestText: snap.latestText,
          latestArtifactCount: snap.latestArtifactCount,
          errorBanner: blockingError,
        });
        const signature = `${snap.latestText}\0${snap.latestArtifactCount}`;

        if (ready) {
          if (signature === lastSignature) {
            stablePolls += 1;
            if (stablePolls >= 2) return snap;
          } else {
            lastSignature = signature;
            stablePolls = 1;
          }
        } else {
          lastSignature = signature;
          stablePolls = 0;
        }
        return undefined;
      },
      {
        timeoutMs: job.workerConfig.completionTimeoutMs,
        pollMs: job.workerConfig.pollMs,
        signal,
        description: "ChatGPT response completion",
      },
    );

    const finalConv = extractChatGptConversation(finalSnap.url);
    const resolvedConv = finalConv.conversationId
      ? finalConv
      : recordedUrl
        ? extractChatGptConversation(recordedUrl)
        : undefined;
    let artifacts: DownloadedArtifact[] = [];
    let artifactWarnings: string[] = [];

    if (job.artifactsCapture) {
      await onPhase("downloading_artifacts");
      const dl = await captureArtifactsOrWarn(
        () => downloadArtifacts(session, baseline.headingCount, artifactsDir, signal, log),
        signal,
        log,
      );
      artifacts = dl.artifacts;
      artifactWarnings = dl.warnings;
    }
    signal.throwIfAborted();

    return {
      responseText: finalSnap.latestText,
      chatUrl: resolvedConv?.conversationId ? resolvedConv.chatUrl : undefined,
      conversationId: resolvedConv?.conversationId,
      artifacts,
      artifactWarnings,
    };
  },
};

export default chatgptDriver;
