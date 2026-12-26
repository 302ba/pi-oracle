import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { BrowserSession, resetAgentBrowserCommandCache, type ExecOptions } from "../../extensions/oracle/browser.ts";
import { DEFAULT_ORACLE_CONFIG } from "../../extensions/oracle/config.ts";
import type { OracleJob } from "../../extensions/oracle/jobs.ts";
import {
  CHATGPT_TIER_STEP,
  chatgptDriver,
  verifyChatGptSliderBounds,
  verifyChatGptSliderSelected,
} from "../../extensions/oracle/providers/chatgpt.ts";
import {
  canonicalizeGrokUrl,
  classifyChatGptBlockingSignal,
  classifyChatGptDialog,
  classifyChatGptSendOutcome,
  classifyPageReadiness,
  detectChatGptContextFullText,
  detectChatGptMessageTooLongText,
  detectUploadErrorText,
  detectUploadQuotaErrorText,
  extractChatGptConversation,
  isGrokStopLabel,
  isSendAccepted,
  isServerAssignedChatGptConversationUrl,
  isTurnComplete,
  normalizeChatGptComposerText,
  sanitizeArtifactName,
  sanitizeDiagnosticText,
  sanitizeDiagnosticUrl,
  waitUntil,
} from "../../extensions/oracle/providers/common.ts";
import { GROK_MODE_LABEL, grokDriver } from "../../extensions/oracle/providers/grok.ts";

test("provider conversation URL helpers parse ChatGPT and strip Grok ?rid= query noise", () => {
  assert.deepEqual(extractChatGptConversation("https://chatgpt.com/c/69e6a8a5-f574-83e7-b58a-74ba1f8fc50d?ref=home"), {
    chatUrl: "https://chatgpt.com/c/69e6a8a5-f574-83e7-b58a-74ba1f8fc50d",
    conversationId: "69e6a8a5-f574-83e7-b58a-74ba1f8fc50d",
  });
  assert.deepEqual(extractChatGptConversation("https://chatgpt.com/"), {
    chatUrl: "https://chatgpt.com/",
  });

  assert.deepEqual(
    canonicalizeGrokUrl("https://grok.com/c/75605147-b547-4a47-98b0-0b557ff83bc7?rid=8e7ff1ea-7f33-4a94-90ea-8c28a5b3eb66"),
    {
      chatUrl: "https://grok.com/c/75605147-b547-4a47-98b0-0b557ff83bc7",
      conversationId: "75605147-b547-4a47-98b0-0b557ff83bc7",
    },
  );
  assert.deepEqual(canonicalizeGrokUrl("https://grok.com/?rid=abc"), {
    chatUrl: "https://grok.com/",
  });
});

test("sanitizeArtifactName prevents path traversal and deduplicates repeated names", () => {
  const used = new Set<string>();
  assert.equal(sanitizeArtifactName("../../etc/passwd", 0, used), "passwd");
  assert.equal(sanitizeArtifactName("report.md", 1, used), "report.md");
  assert.equal(sanitizeArtifactName("report.md", 2, used), "report-2.md");
  assert.equal(sanitizeArtifactName("report.md", 3, used), "report-3.md");
  assert.equal(sanitizeArtifactName("...", 4, used), "artifact-5.bin");
});

test("ChatGPT slider step table and Grok mode labels cover all supported options", () => {
  assert.deepEqual(CHATGPT_TIER_STEP, {
    instant: 0,
    medium: 1,
    high: 2,
    extra_high: 3,
    pro: 4,
  });
  assert.deepEqual(GROK_MODE_LABEL, {
    auto: "Auto",
    fast: "Fast",
    expert: "Expert",
    build: "Build",
    heavy: "Heavy",
  });
});

test("waitUntil retries transient navigation errors and fails fast on non-transient errors", async () => {
  let transientCalls = 0;
  const recovered = await waitUntil(
    async () => {
      transientCalls += 1;
      if (transientCalls < 3) {
        throw new Error("Execution context was destroyed, most likely because of a navigation");
      }
      return "ok";
    },
    { timeoutMs: 2_000, pollMs: 5, description: "transient recovery" },
  );
  assert.equal(recovered, "ok");
  assert.equal(transientCalls, 3);

  let fatalCalls = 0;
  const started = Date.now();
  await assert.rejects(
    () =>
      waitUntil(
        async () => {
          fatalCalls += 1;
          throw new Error("ChatGPT rejected archive upload: file too large");
        },
        { timeoutMs: 10_000, pollMs: 200, description: "fatal rejection" },
      ),
    /ChatGPT rejected archive upload/,
  );
  assert.equal(fatalCalls, 1);
  assert.ok(Date.now() - started < 1_000, "non-transient error must fail fast without waiting for timeout");
});

test("follow-up send acceptance, artifact-only completion, and Grok stop label matching", () => {
  assert.equal(
    isSendAccepted({
      isFollowUp: true,
      preSendUrl: "https://chatgpt.com/c/abc123",
      currentUrl: "https://chatgpt.com/c/abc123",
      isGenerating: false,
      hasNewTurn: false,
    }),
    false,
  );
  assert.equal(
    isSendAccepted({
      isFollowUp: true,
      preSendUrl: "https://chatgpt.com/c/abc123",
      currentUrl: "https://chatgpt.com/c/abc123",
      isGenerating: true,
      hasNewTurn: false,
    }),
    true,
  );
  assert.equal(
    isSendAccepted({
      isFollowUp: false,
      preSendUrl: "https://chatgpt.com/",
      currentUrl: "https://chatgpt.com/c/new999",
      isGenerating: false,
      hasNewTurn: false,
    }),
    true,
  );

  assert.equal(
    isTurnComplete({
      isGenerating: false,
      hasNewTurn: true,
      copyReady: true,
      latestText: "",
      latestArtifactCount: 1,
    }),
    true,
  );
  assert.equal(
    isTurnComplete({
      isGenerating: false,
      hasNewTurn: true,
      copyReady: true,
      latestText: "",
      latestArtifactCount: 0,
    }),
    false,
  );
  assert.equal(
    isTurnComplete({
      isGenerating: true,
      hasNewTurn: true,
      copyReady: true,
      latestText: "partial",
      latestArtifactCount: 1,
    }),
    false,
  );
  assert.equal(
    isTurnComplete({
      isGenerating: false,
      hasNewTurn: true,
      copyReady: true,
      latestText: "partial answer before disconnect",
      latestArtifactCount: 0,
      errorBanner: "Something went wrong",
    }),
    false,
  );

  assert.equal(isGrokStopLabel("Stop model response"), true);
  assert.equal(isGrokStopLabel("Stop generating"), true);
  assert.equal(isGrokStopLabel("Stop"), true);
  assert.equal(isGrokStopLabel("Copy response"), false);
});

test("ChatGPT slider verification rejects missing slider, unknown ranges, missing announcements, and mismatches", () => {
  assert.throws(
    () => verifyChatGptSliderBounds({ found: false, min: null, max: null, now: null }, "instant"),
    /not found/i,
  );
  assert.throws(
    () => verifyChatGptSliderBounds({ found: true, min: null, max: 4, now: 0 }, "instant"),
    /missing ARIA numeric bounds/i,
  );
  assert.throws(
    () => verifyChatGptSliderBounds({ found: true, min: 0, max: 2, now: 0, announcement: "Medium, 2 of 3" }, "instant"),
    /unsupported.*0\.\.2/i,
  );
  assert.throws(
    () => verifyChatGptSliderBounds({ found: true, min: 0, max: 5, now: 4, announcement: "Sol, 5 of 6" }, "pro"),
    /unsupported.*0\.\.5/i,
  );
  assert.throws(
    () => verifyChatGptSliderSelected({ found: true, min: 0, max: 4, now: 4 }, "pro"),
    /no accessible tier announcement/i,
  );
  assert.throws(
    () => verifyChatGptSliderSelected({ found: true, min: 0, max: 4, now: 4, announcement: "Instant, 1 of 5" }, "pro"),
    /announcement mismatch/i,
  );
  assert.throws(
    () => verifyChatGptSliderSelected({ found: true, min: 0, max: 4, now: 2, announcement: "Extra high, 4 of 5" }, "high"),
    /announcement mismatch/i,
  );
  assert.doesNotThrow(() =>
    verifyChatGptSliderSelected({ found: true, min: 0, max: 4, now: 4, announcement: "Pro, 5 of 5" }, "pro"),
  );
});

test("classifyPageReadiness distinguishes ready, login_required, challenge, outage, and loading", () => {
  assert.equal(
    classifyPageReadiness({ authenticated: true, bodyText: "Ask anything", hasComposer: true, hasModelButton: true }),
    "ready",
  );
  assert.equal(
    classifyPageReadiness({ authenticated: true, bodyText: "Ask anything", hasComposer: true, hasModelButton: false }),
    "ready",
  );
  assert.equal(
    classifyPageReadiness({
      authenticated: true,
      bodyText: "User: debug Cloudflare captcha verification error in our Worker",
      hasComposer: true,
      hasModelButton: true,
    }),
    "ready",
  );
  assert.equal(
    classifyPageReadiness({ authenticated: false, authReason: "login_required", bodyText: "Log in", hasComposer: false, hasModelButton: false }),
    "login_required",
  );
  assert.equal(
    classifyPageReadiness({
      authenticated: false,
      authReason: "redirected",
      url: "https://auth.openai.com/log-in",
      bodyText: "Welcome back",
      hasComposer: false,
      hasModelButton: false,
    }),
    "login_required",
  );
  assert.equal(
    classifyPageReadiness({
      authenticated: false,
      authReason: "redirected",
      url: "about:blank",
      bodyText: "",
      hasComposer: false,
      hasModelButton: false,
    }),
    "loading",
  );
  assert.equal(
    classifyPageReadiness({ authenticated: false, bodyText: "Just a moment... Verify you are human", hasComposer: false, hasModelButton: false }),
    "challenge",
  );
  assert.equal(
    classifyPageReadiness({ authenticated: false, bodyText: "502 Bad Gateway", hasComposer: false, hasModelButton: false }),
    "outage",
  );
  assert.equal(
    classifyPageReadiness({ authenticated: true, bodyText: "Loading workspace...", hasComposer: false, hasModelButton: false }),
    "loading",
  );

  assert.match(
    detectUploadErrorText({ formText: "context.tar.zst\nCould not upload context.tar.zst", newAlerts: [] }) ?? "",
    /Could not upload/i,
  );
  assert.match(
    detectUploadErrorText({
      formText: "Failed upload: Please ensure your network settings allow access to this site (files.oaiusercontent.com)",
      newAlerts: [],
    }) ?? "",
    /files\.oaiusercontent\.com/i,
  );
  assert.match(
    detectUploadErrorText({ formText: "context.tar.zst", newAlerts: ["Unable to upload file"] }) ?? "",
    /Unable to upload/i,
  );
  assert.equal(detectUploadErrorText({ formText: "context.tar.zst\nAsk anything", newAlerts: [] }), undefined);
});

test("ChatGPT context-full, message-too-long, and upload-quota text detectors stay distinct", () => {
  assert.equal(
    detectChatGptContextFullText([
      "Context window full\nStart a new chat with an automatic summary of this conversation, or upgrade to continue here.",
    ]),
    "Context window full",
  );
  assert.equal(
    detectChatGptContextFullText(["The message you submitted was too long."]),
    undefined,
  );
  assert.equal(
    detectChatGptContextFullText(["You have reached your file upload limit."]),
    undefined,
  );

  assert.equal(
    detectChatGptMessageTooLongText(["The message you submitted was too long."]),
    "The message you submitted was too long.",
  );
  assert.equal(detectChatGptMessageTooLongText(["Context window full"]), undefined);

  assert.match(
    detectUploadQuotaErrorText({ formText: "", newAlerts: ["You have reached your daily file upload limit."] }) ?? "",
    /file upload limit/i,
  );
  assert.match(
    detectUploadQuotaErrorText({ formText: "context.tar.zst\nFile upload limit reached. Upgrade to Plus to upload more.", newAlerts: [] }) ?? "",
    /file upload limit/i,
  );
  assert.equal(detectUploadQuotaErrorText({ formText: "Unable to upload context.tar.zst", newAlerts: [] }), undefined);
});

test("classifyChatGptDialog separates blocked, benign, and indeterminate dialogs", () => {
  assert.equal(classifyChatGptDialog(undefined), "none");
  assert.equal(classifyChatGptDialog("   "), "none");
  assert.equal(classifyChatGptDialog("Context window full. Start a new chat."), "blocked");
  assert.equal(classifyChatGptDialog("The message you submitted was too long."), "blocked");
  assert.equal(classifyChatGptDialog("Verify you are human"), "blocked");
  assert.equal(classifyChatGptDialog("Too many requests. Rate limit exceeded."), "blocked");
  assert.equal(classifyChatGptDialog("Session expired. Please sign in to continue."), "blocked");
  assert.equal(classifyChatGptDialog("Keyboard shortcuts"), "ignored_benign");
  assert.equal(classifyChatGptDialog("File preview: report.md"), "ignored_benign");
  assert.equal(classifyChatGptDialog("New feature available: try Canvas!"), "indeterminate");
});

test("classifyChatGptSendOutcome requires baseline transitions and blocks rejections before acceptance", () => {
  const base = {
    isFollowUp: false,
    preSendUrl: "https://chatgpt.com/",
    currentUrl: "https://chatgpt.com/",
    baselineIsGenerating: false,
    isGenerating: false,
    hasNewTurn: false,
  };

  // Accepted transitions
  assert.deepEqual(classifyChatGptSendOutcome({ ...base, isGenerating: true }), {
    outcome: "accepted",
    reason: "generation_started",
  });
  assert.deepEqual(classifyChatGptSendOutcome({ ...base, hasNewTurn: true }), {
    outcome: "accepted",
    reason: "new_turn",
  });
  assert.deepEqual(
    classifyChatGptSendOutcome({
      ...base,
      currentUrl: "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60",
    }),
    { outcome: "accepted", reason: "conversation_url" },
  );

  // Non-transitions stay indeterminate
  assert.equal(classifyChatGptSendOutcome(base).outcome, "indeterminate");
  assert.equal(
    classifyChatGptSendOutcome({ ...base, baselineIsGenerating: true, isGenerating: true }).outcome,
    "indeterminate",
  );
  assert.equal(
    classifyChatGptSendOutcome({ ...base, currentUrl: "https://chatgpt.com/c/local-chatgpt" }).outcome,
    "indeterminate",
  );
  assert.equal(isServerAssignedChatGptConversationUrl("https://chatgpt.com/c/local-chatgpt"), false);
  assert.equal(isServerAssignedChatGptConversationUrl("https://chatgpt.com/c/new"), false);
  assert.equal(
    isServerAssignedChatGptConversationUrl("https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60"),
    true,
  );

  // Blocked always beats accepted (even on URL change)
  const uuidUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
  assert.equal(
    classifyChatGptSendOutcome({ ...base, currentUrl: uuidUrl, contextFullBanner: "Context window full" }).outcome,
    "blocked",
  );
  assert.equal(
    classifyChatGptSendOutcome({ ...base, currentUrl: uuidUrl, messageTooLongBanner: "Message is too long" }).outcome,
    "blocked",
  );
  assert.equal(
    classifyChatGptSendOutcome({ ...base, currentUrl: uuidUrl, challengeText: "Verify you are human" }).outcome,
    "blocked",
  );
  assert.deepEqual(
    classifyChatGptSendOutcome({ ...base, currentUrl: uuidUrl, rateLimitText: "Too many requests" }),
    { outcome: "blocked", reason: "rate_limit", detail: "Too many requests" },
  );
  assert.deepEqual(
    classifyChatGptSendOutcome({ ...base, currentUrl: uuidUrl, serviceOutageText: "503 Service Unavailable" }),
    { outcome: "blocked", reason: "service_outage", detail: "503 Service Unavailable" },
  );
  assert.equal(
    classifyChatGptSendOutcome({ ...base, currentUrl: uuidUrl, errorBanner: "Something went wrong" }).outcome,
    "blocked",
  );
  assert.equal(
    classifyChatGptSendOutcome({ ...base, currentUrl: uuidUrl, dialogClass: "blocked", dialogText: "Rate limit exceeded" }).outcome,
    "blocked",
  );

  // Dialogs never count as acceptance on their own
  assert.equal(
    classifyChatGptSendOutcome({ ...base, dialogClass: "indeterminate", dialogText: "Unknown popup" }).outcome,
    "indeterminate",
  );
  assert.equal(
    classifyChatGptSendOutcome({ ...base, dialogClass: "ignored_benign", dialogText: "Keyboard shortcuts" }).outcome,
    "indeterminate",
  );
  // Unknown dialog does not block genuine generation transition
  assert.equal(
    classifyChatGptSendOutcome({ ...base, isGenerating: true, dialogClass: "indeterminate", dialogText: "Tips" }).outcome,
    "accepted",
  );

  // Diagnostic sanitization strips query/hash and collapses/truncates long strings
  assert.equal(
    sanitizeDiagnosticUrl("https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60?token=secret#frag"),
    "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60",
  );
  assert.equal(sanitizeDiagnosticText("line1\n   line2", 160), "line1 line2");
  assert.equal(sanitizeDiagnosticText("a".repeat(200), 20).length, 20);
});

test("classifyChatGptBlockingSignal covers all seven reasons and enforces precedence", () => {
  assert.equal(classifyChatGptBlockingSignal({}), undefined);
  assert.equal(classifyChatGptBlockingSignal({ dialogClass: "none", dialogText: "Ignored" }), undefined);
  assert.equal(classifyChatGptBlockingSignal({ dialogClass: "ignored_benign", dialogText: "Keyboard shortcuts" }), undefined);
  assert.equal(classifyChatGptBlockingSignal({ dialogClass: "indeterminate", dialogText: "Tips" }), undefined);

  assert.deepEqual(classifyChatGptBlockingSignal({ contextFullBanner: "Context window full" }), {
    reason: "context_full",
    detail: "Context window full",
  });
  assert.deepEqual(classifyChatGptBlockingSignal({ messageTooLongBanner: "Message is too long" }), {
    reason: "message_too_long",
    detail: "Message is too long",
  });
  assert.deepEqual(classifyChatGptBlockingSignal({ challengeText: "Verify you are human" }), {
    reason: "challenge",
    detail: "Verify you are human",
  });
  assert.deepEqual(classifyChatGptBlockingSignal({ rateLimitText: "Rate limit exceeded" }), {
    reason: "rate_limit",
    detail: "Rate limit exceeded",
  });
  assert.deepEqual(classifyChatGptBlockingSignal({ serviceOutageText: "503 Service Unavailable" }), {
    reason: "service_outage",
    detail: "503 Service Unavailable",
  });
  assert.deepEqual(classifyChatGptBlockingSignal({ errorBanner: "Something went wrong" }), {
    reason: "error_banner",
    detail: "Something went wrong",
  });
  assert.deepEqual(
    classifyChatGptBlockingSignal({ dialogClass: "blocked", dialogText: "Session expired. Please sign in to continue." }),
    {
      reason: "dialog",
      detail: "Session expired. Please sign in to continue.",
    },
  );

  // Precedence: context_full > message_too_long > challenge > rate_limit > service_outage > error_banner > dialog
  assert.equal(
    classifyChatGptBlockingSignal({
      contextFullBanner: "Context window full",
      messageTooLongBanner: "Message is too long",
      challengeText: "Verify you are human",
      rateLimitText: "Rate limit exceeded",
      serviceOutageText: "503 Service Unavailable",
      errorBanner: "Something went wrong",
      dialogClass: "blocked",
      dialogText: "Session expired",
    })?.reason,
    "context_full",
  );
  assert.equal(
    classifyChatGptBlockingSignal({
      messageTooLongBanner: "Message is too long",
      challengeText: "Verify you are human",
      rateLimitText: "Rate limit exceeded",
      serviceOutageText: "503 Service Unavailable",
      errorBanner: "Something went wrong",
      dialogClass: "blocked",
      dialogText: "Session expired",
    })?.reason,
    "message_too_long",
  );
  assert.equal(
    classifyChatGptBlockingSignal({
      challengeText: "Verify you are human",
      rateLimitText: "Rate limit exceeded",
      serviceOutageText: "503 Service Unavailable",
      errorBanner: "Something went wrong",
      dialogClass: "blocked",
      dialogText: "Session expired",
    })?.reason,
    "challenge",
  );
  assert.equal(
    classifyChatGptBlockingSignal({
      rateLimitText: "Rate limit exceeded",
      serviceOutageText: "503 Service Unavailable",
      errorBanner: "Something went wrong",
      dialogClass: "blocked",
      dialogText: "Session expired",
    })?.reason,
    "rate_limit",
  );
  assert.equal(
    classifyChatGptBlockingSignal({
      serviceOutageText: "503 Service Unavailable",
      errorBanner: "Something went wrong",
      dialogClass: "blocked",
      dialogText: "Session expired",
    })?.reason,
    "service_outage",
  );
  assert.equal(
    classifyChatGptBlockingSignal({
      errorBanner: "Something went wrong",
      dialogClass: "blocked",
      dialogText: "Session expired",
    })?.reason,
    "error_banner",
  );
});

test("normalizeChatGptComposerText normalizes editor artifacts while preserving indentation and spacing", () => {
  // Equivalent browser/editor DOM representations
  const baseCode = "  const x =  1;\n    return x;";
  assert.equal(normalizeChatGptComposerText("  const x =  1;\r\n    return x;"), baseCode);
  assert.equal(normalizeChatGptComposerText("  const x =  1;\r    return x;"), baseCode);
  assert.equal(normalizeChatGptComposerText("\u00a0\u00a0const x =\u00a0 1;\n\u00a0\u00a0\u00a0\u00a0return x;"), baseCode);
  assert.equal(normalizeChatGptComposerText("\ufeff  const\u200b x =  1;\n    return x;\u200b"), baseCode);
  assert.equal(normalizeChatGptComposerText("\n\n  const x =  1;\n\n    return x;\n\n"), baseCode);
  assert.equal(normalizeChatGptComposerText("Para 1\nPara 2"), normalizeChatGptComposerText("Para 1\n\nPara 2"));
  assert.equal(normalizeChatGptComposerText("Para 1\n\nPara 2"), normalizeChatGptComposerText("Para 1\n\n\nPara 2"));
  assert.equal(normalizeChatGptComposerText("Para 1\n   \nPara 2"), normalizeChatGptComposerText("Para 1\nPara 2"));
  assert.equal(normalizeChatGptComposerText("\treturn x;"), "\treturn x;");

  // Semantically distinct or corrupted inputs must NOT compare equal
  assert.notEqual(normalizeChatGptComposerText("const x =  1;\n    return x;"), baseCode);
  assert.notEqual(normalizeChatGptComposerText("const x = 1;\nreturn x;"), baseCode);
  assert.notEqual(normalizeChatGptComposerText("  const x = 1;\n    return x;"), baseCode);
  assert.notEqual(normalizeChatGptComposerText(" return x;"), "\treturn x;");
  assert.notEqual(normalizeChatGptComposerText("  return x;"), "\treturn x;");
  assert.notEqual(normalizeChatGptComposerText("Line 1 Line 2"), normalizeChatGptComposerText("Line 1\nLine 2"));
  assert.notEqual(normalizeChatGptComposerText("Line 1"), normalizeChatGptComposerText("Line 1\nLine 2"));
  assert.notEqual(
    normalizeChatGptComposerText("Line 1\nLine 2\nLine 1\nLine 2"),
    normalizeChatGptComposerText("Line 1\nLine 2"),
  );
  assert.notEqual(normalizeChatGptComposerText("  const y =  1;\n    return x;"), baseCode);
});

test("provider drivers read completed turns through real Chromium DOM", { timeout: 240_000 }, async (t) => {
  const root = await mkdtemp(join(tmpdir(), "oracle-dom-"));
  const dataDir = join(root, "data");
  const sockDir = await mkdtemp(join(process.platform === "win32" ? tmpdir() : "/tmp", "ora-d-"));
  await mkdir(dataDir, { recursive: true });

  const oldEnv = {
    PI_ORACLE_DATA_DIR: process.env.PI_ORACLE_DATA_DIR,
    AGENT_BROWSER_SOCKET_DIR: process.env.AGENT_BROWSER_SOCKET_DIR,
  };
  Object.assign(process.env, {
    PI_ORACLE_DATA_DIR: dataDir,
    AGENT_BROWSER_SOCKET_DIR: sockDir,
  });

  class FixtureSession extends BrowserSession {
    html = "";
    bypassAuthReadiness = false;
    override open(_url: string, opts?: ExecOptions) {
      return super.open(`data:text/html,${encodeURIComponent(this.html)}`, opts);
    }
    override evalJson<T>(js: string, opts?: ExecOptions): Promise<T> {
      if (js.includes("const authenticated = ")) {
        return super.evalJson<T>("({ authenticated: true })", opts);
      }
      if (this.bypassAuthReadiness && js.includes("hasModelButton")) {
        return Promise.resolve({ bodyText: "", hasComposer: true, hasModelButton: true, noticeTexts: [] } as T);
      }
      return super.evalJson<T>(js, opts);
    }
  }
  const session = new FixtureSession(`oracle-fixture-${randomUUID().slice(0, 8)}`);
  t.after(async () => {
    await session.close();
    for (const [k, v] of Object.entries(oldEnv)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
    await rm(sockDir, { recursive: true, force: true });
    await rm(root, { recursive: true, force: true });
  });
  try {
    await session.open("");
  } catch (error) {
    if (error instanceof Error && /no compatible browser|chrome.*not found|no chrome/i.test(error.message)) {
      t.skip(error.message);
      return;
    }
    throw error;
  }
  const markdown = '<div class="prose"><div class="markdown">First block</div></div><div class="markdown">Second block</div>';
  const copyButton = '<button aria-label="Copy"></button>';
  const run = (provider: "chatgpt" | "grok", html: string, completionTimeoutMs = 750, pollMs = 30) => {
    session.html = html;
    return (provider === "chatgpt" ? chatgptDriver : grokDriver).run({
      session,
      job: {
        id: "turn-fixture",
        provider,
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        mode: "auto",
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs, completionTimeoutMs },
      },
      prompt: "Test prompt",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(7_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
  };
  const chatHtml = (assistant: string, { sidebar = "", user = "", copy = true } = {}) => `
    <nav>${sidebar}</nav><main>
      <button aria-label="Select ChatGPT model" onclick="document.querySelector('#slider').hidden = false">Model</button>
      <div id="slider" hidden><div data-radix-popper-content-wrapper><div role="slider" aria-valuemin="0"
        aria-valuemax="4" aria-valuenow="0" aria-valuetext="Instant"></div></div></div>
      <script>document.onkeydown = (event) => { if (event.key === "Escape") document.querySelector("#slider").remove(); };</script>
      <div id="prompt-textarea" contenteditable="true"></div>
      <button data-testid="send-button" disabled onclick="document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true))">Send</button>
      <script>
        document.querySelector('#prompt-textarea').addEventListener('input', () => {
          document.querySelector('[data-testid="send-button"]').disabled = false;
        });
      </script>
      <div id="reply"></div>
      <template id="turn">
        <div data-turn-key="user"><div>Test prompt</div>${user}</div>
        <div data-turn-key="assistant"><div data-final-response><h4 data-conversation-role="assistant">ChatGPT said:</h4>
          <div data-response-body>${assistant}</div></div>${copy ? copyButton : ""}</div>
      </template>
    </main>`;
  await t.test("ChatGPT ignores sidebar titles when checking generation", async () => {
    const result = await run("chatgpt", chatHtml("Done", { sidebar: "<button>How to stop a timer</button>" }));
    assert.equal(result.responseText, "Done");
  });
  await t.test("ChatGPT cannot complete with only the user's copy control", async () => {
    await assert.rejects(
      run("chatgpt", chatHtml("Partial answer", { user: copyButton, copy: false }), 150, 20),
      /waiting for ChatGPT response completion/,
    );
  });
  await t.test("ChatGPT reads all markdown blocks once", async () => {
    const result = await run("chatgpt", chatHtml(markdown));
    assert.equal(result.responseText, "First block\n\nSecond block");
  });
  await t.test("ChatGPT waits for delayed Send activation after recognized input", async () => {
    const html = `
      <main><form>
        <div id="prompt-textarea" contenteditable="true" role="textbox"></div>
        <button data-testid="send-button" disabled onclick="window.__sendClicks=(window.__sendClicks||0)+1;document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true))">Send</button>
      </form>
      <script>
        document.querySelector('#prompt-textarea').addEventListener('input', () => {
          setTimeout(() => { document.querySelector('[data-testid="send-button"]').disabled = false; }, 350);
        });
      </script>
      <div id="reply"></div>
      <template id="turn">
        <div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Delayed OK</div><button aria-label="Copy"></button></div>
      </template></main>`;
    const result = await run("chatgpt", html, 2_000, 30);
    assert.equal(result.responseText, "Delayed OK");
  });
  await t.test("ChatGPT never clicks unrelated form submit button", async () => {
    const html = `
      <main>
        <form id="unrelated"><button type="submit" id="unrelated-btn" onclick="event.preventDefault();window.__unrelatedClicks=(window.__unrelatedClicks||0)+1">Search</button></form>
        <form id="composer-form">
          <div id="prompt-textarea" contenteditable="true" role="textbox"></div>
          <button data-testid="send-button" disabled>Send</button>
        </form>
      </main>`;
    let archiveDeleted = false;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "unrelated-submit-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(3_500),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => { archiveDeleted = true; },
        onConversation: async () => {},
      }),
      /did not become enabled|aborted|Timed out/i,
    );
    const clicks = await session.evalJson<number>("window.__unrelatedClicks || 0");
    assert.equal(clicks, 0);
    assert.equal(archiveDeleted, false);
  });
  await t.test("ChatGPT supports composer without owning form using explicit scoped Send button", async () => {
    const html = `
      <main>
        <form id="unrelated"><button type="submit" onclick="event.preventDefault();window.__unrelatedClicks=(window.__unrelatedClicks||0)+1">Search</button></form>
        <div class="composer-box">
          <div aria-label="Ask ChatGPT" contenteditable="true" role="textbox"></div>
          <button aria-label="Send prompt" disabled onclick="document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true))">Send</button>
        </div>
        <script>
          document.querySelector('[aria-label="Ask ChatGPT"]').addEventListener('input', () => {
            document.querySelector('[aria-label="Send prompt"]').disabled = false;
          });
        </script>
        <div id="reply"></div>
        <template id="turn">
          <div data-turn-key="a2"><h4>ChatGPT said:</h4><div class="markdown">Formless OK</div><button aria-label="Copy"></button></div>
        </template>
      </main>`;
    const result = await run("chatgpt", html, 2_000, 30);
    assert.equal(result.responseText, "Formless OK");
    const clicks = await session.evalJson<number>("window.__unrelatedClicks || 0");
    assert.equal(clicks, 0);
  });
  await t.test("ChatGPT fails safely without clicking when visually inserted text is ignored by app", async () => {
    const html = `
      <main><form>
        <div aria-label="Ask ChatGPT" contenteditable="true" role="textbox"></div>
        <button data-testid="send-button" disabled onclick="window.__ignoredSendClicks=(window.__ignoredSendClicks||0)+1">Send</button>
      </form></main>`;
    let archiveDeleted = false;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "ignored-text-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(3_500),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => { archiveDeleted = true; },
        onConversation: async () => {},
      }),
      /did not become enabled|aborted|Timed out/i,
    );
    const clicks = await session.evalJson<number>("window.__ignoredSendClicks || 0");
    assert.equal(clicks, 0);
    assert.equal(archiveDeleted, false);
  });
  await t.test("ChatGPT inserts multiline indented prompts with repeated spaces and tabs without paste fallback", async () => {
    const runPromptFixture = async (id: string, promptText: string, style: string) => {
      const html = `
        <main><form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="${style}"></div>
          <button data-testid="send-button" disabled onclick="
            window.__sendClicks = (window.__sendClicks || 0) + 1;
            window.__submittedText = document.querySelector('#prompt-textarea').innerText;
            document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true));
          ">Send</button>
        </form>
        <div id="reply"></div>
        <template id="turn">
          <div data-turn-key="a-ml"><h4>ChatGPT said:</h4><div class="markdown">Multiline OK</div><button aria-label="Copy"></button></div>
        </template>
        <script>
          window.__pasteCount = 0;
          const editor = document.querySelector('#prompt-textarea');
          editor.addEventListener('paste', () => { window.__pasteCount += 1; });
          editor.addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script></main>`;
      session.html = html;
      const result = await chatgptDriver.run({
        session,
        job: {
          id,
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
        },
        prompt: promptText,
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(7_000),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      });
      const stats = await session.evalJson<{ pasteCount: number; sendClicks: number; submittedText: string }>(
        `JSON.stringify({ pasteCount: window.__pasteCount || 0, sendClicks: window.__sendClicks || 0, submittedText: window.__submittedText || "" })`,
      );
      return { result, stats };
    };

    const nbspPrompt = "Review:\n\n  const x = 1;\n    return x;";
    const nbspRun = await runPromptFixture("multiline-nbsp-fixture", nbspPrompt, "min-height:40px");
    assert.equal(nbspRun.result.responseText, "Multiline OK");
    assert.equal(nbspRun.stats.pasteCount, 0);
    assert.equal(nbspRun.stats.sendClicks, 1);
    assert.ok(nbspRun.stats.submittedText.includes("\u00a0"), "Chromium default contenteditable should emit NBSP for leading indentation");
    assert.equal(normalizeChatGptComposerText(nbspRun.stats.submittedText), normalizeChatGptComposerText(nbspPrompt));

    const tabPrompt = "fn():\n\tconst x =  1;\n\t  return x;";
    const tabRun = await runPromptFixture("multiline-tab-fixture", tabPrompt, "min-height:40px;white-space:pre-wrap");
    assert.equal(tabRun.result.responseText, "Multiline OK");
    assert.equal(tabRun.stats.pasteCount, 0);
    assert.equal(tabRun.stats.sendClicks, 1);
    assert.equal(normalizeChatGptComposerText(tabRun.stats.submittedText), normalizeChatGptComposerText(tabPrompt));
    assert.ok(tabRun.stats.submittedText.includes("\t"), "tab indentation must be preserved");
  });
  await t.test("ChatGPT accepts ProseMirror paragraph blocks and rejects lost indentation or collapsed spaces", async () => {
    const pmPrompt = "Header:\n  const x =  1;\n\n    return x;";
    session.html = `
      <main><form>
        <div id="prompt-textarea" contenteditable="true" role="textbox" style="min-height:40px;white-space:pre-wrap"></div>
        <button data-testid="send-button" disabled onclick="
          window.__sendClicks = (window.__sendClicks || 0) + 1;
          window.__submittedText = document.querySelector('#prompt-textarea').innerText;
          document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true));
        ">Send</button>
      </form>
      <div id="reply"></div>
      <template id="turn">
        <div data-turn-key="a-pm"><h4>ChatGPT said:</h4><div class="markdown">ProseMirror OK</div><button aria-label="Copy"></button></div>
      </template>
      <script>
        window.__pasteCount = 0;
        const editor = document.querySelector('#prompt-textarea');
        editor.addEventListener('paste', () => { window.__pasteCount += 1; });
        editor.addEventListener('input', () => {
          if (editor.dataset.rendered === '1') return;
          editor.dataset.rendered = '1';
          const lines = (editor.innerText || '').replace(/\\r\\n?/g, '\\n').split('\\n');
          editor.innerHTML = lines.map((line) => line.length ? '<p>' + line + '</p>' : '<p><br></p>').join('');
          document.querySelector('[data-testid="send-button"]').disabled = false;
        });
      </script></main>`;
    const pmResult = await chatgptDriver.run({
      session,
      job: {
        id: "prosemirror-paragraphs-fixture",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
      },
      prompt: pmPrompt,
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(7_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    assert.equal(pmResult.responseText, "ProseMirror OK");
    const pmStats = await session.evalJson<{ pasteCount: number; sendClicks: number; submittedText: string }>(
      `JSON.stringify({ pasteCount: window.__pasteCount || 0, sendClicks: window.__sendClicks || 0, submittedText: window.__submittedText || "" })`,
    );
    assert.equal(pmStats.pasteCount, 0);
    assert.equal(pmStats.sendClicks, 1);
    assert.ok(pmStats.submittedText.includes("\n\n"), "fixture should render paragraph breaks as double newlines");

    // Reject editor rewriting that loses indentation and collapses repeated spaces.
    session.html = `
      <main><form>
        <div id="prompt-textarea" contenteditable="true" role="textbox" style="min-height:40px;white-space:pre-wrap"></div>
        <button data-testid="send-button" disabled onclick="window.__sendClicks=(window.__sendClicks||0)+1">Send</button>
      </form>
      <script>
        const editor = document.querySelector('#prompt-textarea');
        editor.addEventListener('input', () => {
          editor.innerHTML = '<p>const x = 1;</p><p>return x;</p>';
          document.querySelector('[data-testid="send-button"]').disabled = false;
        });
      </script></main>`;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "lost-indentation-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 1_500 },
        },
        prompt: "  const x =  1;\n    return x;",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(5_000),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      }),
      /did not accept prompt text|did not become enabled/,
    );
    const badClicks = await session.evalJson<number>("window.__sendClicks || 0");
    assert.equal(badClicks, 0);
  });
  await t.test("ChatGPT paste fallback clears or replaces partial content without duplicating and rejects appended duplicates", async () => {
    const promptText = "Line 1\n  Line 2";
    const makeHtml = (deleteSucceeds: boolean, brokenAppendPaste: boolean) => `
      <main><form>
        <div id="prompt-textarea" contenteditable="true" role="textbox" style="min-height:40px;white-space:pre-wrap"></div>
        <button data-testid="send-button" disabled onclick="
          window.__sendClicks = (window.__sendClicks || 0) + 1;
          window.__submittedText = document.querySelector('#prompt-textarea').innerText;
          document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true));
        ">Send</button>
      </form>
      <div id="reply"></div>
      <template id="turn">
        <div data-turn-key="a-paste"><h4>ChatGPT said:</h4><div class="markdown">Paste OK</div><button aria-label="Copy"></button></div>
      </template>
      <script>
        window.__deleteCalls = 0;
        window.__pasteCalls = 0;
        const editor = document.querySelector('#prompt-textarea');
        document.execCommand = (cmd) => {
          if (cmd === 'insertText') {
            editor.textContent = 'PARTIAL ';
            return false;
          }
          if (cmd === 'delete') {
            window.__deleteCalls += 1;
            if (${deleteSucceeds}) {
              editor.innerHTML = '';
              return true;
            }
            return false;
          }
          return false;
        };
        editor.addEventListener('paste', (event) => {
          event.preventDefault();
          window.__pasteCalls += 1;
          const pasted = event.clipboardData.getData('text/plain');
          if (${brokenAppendPaste}) {
            editor.textContent += pasted;
          } else {
            const sel = window.getSelection();
            if (sel && sel.rangeCount > 0) {
              const range = sel.getRangeAt(0);
              range.deleteContents();
              range.insertNode(document.createTextNode(pasted));
            }
          }
          document.querySelector('[data-testid="send-button"]').disabled = false;
        });
      </script></main>`;

    // Case A: delete succeeds and clears partial text before paste.
    session.html = makeHtml(true, false);
    const resA = await chatgptDriver.run({
      session,
      job: {
        id: "paste-delete-ok-fixture",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
      },
      prompt: promptText,
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(7_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    assert.equal(resA.responseText, "Paste OK");
    const statsA = await session.evalJson<{ deleteCalls: number; pasteCalls: number; sendClicks: number; submittedText: string }>(
      `JSON.stringify({ deleteCalls: window.__deleteCalls || 0, pasteCalls: window.__pasteCalls || 0, sendClicks: window.__sendClicks || 0, submittedText: window.__submittedText || "" })`,
    );
    assert.equal(statsA.deleteCalls, 1);
    assert.equal(statsA.pasteCalls, 1);
    assert.equal(statsA.sendClicks, 1);
    assert.equal(statsA.submittedText, promptText);

    // Case B: delete ignored, but re-select-all lets paste replace partial text cleanly.
    session.html = makeHtml(false, false);
    const resB = await chatgptDriver.run({
      session,
      job: {
        id: "paste-reselect-ok-fixture",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
      },
      prompt: promptText,
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(7_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    assert.equal(resB.responseText, "Paste OK");
    const statsB = await session.evalJson<{ deleteCalls: number; pasteCalls: number; sendClicks: number; submittedText: string }>(
      `JSON.stringify({ deleteCalls: window.__deleteCalls || 0, pasteCalls: window.__pasteCalls || 0, sendClicks: window.__sendClicks || 0, submittedText: window.__submittedText || "" })`,
    );
    assert.equal(statsB.deleteCalls, 1);
    assert.equal(statsB.pasteCalls, 1);
    assert.equal(statsB.sendClicks, 1);
    assert.equal(statsB.submittedText, promptText);

    // Case C: broken paste appends instead of replacing -> must fail without clicking Send.
    session.html = makeHtml(false, true);
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "paste-broken-append-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 1_500 },
        },
        prompt: promptText,
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(5_000),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      }),
      /did not accept prompt text/,
    );
    const brokenClicks = await session.evalJson<number>("window.__sendClicks || 0");
    assert.equal(brokenClicks, 0);
  });
  await t.test("ChatGPT does not trigger delete or paste fallback when beforeinput inserts exact prompt", async () => {
    const promptText = "Line 1\n  const x =  1;\n    return x;";
    session.html = `
      <main><form>
        <div id="prompt-textarea" contenteditable="true" role="textbox" style="min-height:40px;white-space:pre-wrap"></div>
        <button data-testid="send-button" disabled onclick="
          window.__sendClicks = (window.__sendClicks || 0) + 1;
          window.__submittedText = document.querySelector('#prompt-textarea').innerText;
          document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true));
        ">Send</button>
      </form>
      <div id="reply"></div>
      <template id="turn">
        <div data-turn-key="a-beforeinput"><h4>ChatGPT said:</h4><div class="markdown">BeforeInput OK</div><button aria-label="Copy"></button></div>
      </template>
      <script>
        window.__insertReturned = null;
        window.__deleteCalls = 0;
        window.__pasteCalls = 0;
        const origExecCommand = document.execCommand.bind(document);
        const editor = document.querySelector('#prompt-textarea');
        document.execCommand = (cmd, showUI, value) => {
          // Chromium's native execCommand("insertText") does not dispatch beforeinput directly;
          // dispatch a cancelable beforeinput event so the fixture mirrors editors whose
          // beforeinput handler prevents default, applies the text itself, and causes
          // execCommand("insertText") to return false.
          if (cmd === 'insertText') {
            const ev = new InputEvent('beforeinput', {
              bubbles: true,
              cancelable: true,
              inputType: 'insertText',
              data: typeof value === 'string' ? value : '',
            });
            const allowed = editor.dispatchEvent(ev);
            const result = allowed ? origExecCommand(cmd, showUI, value) : false;
            window.__insertReturned = result;
            return result;
          }
          const result = origExecCommand(cmd, showUI, value);
          if (cmd === 'delete') window.__deleteCalls += 1;
          return result;
        };
        editor.addEventListener('beforeinput', (event) => {
          if (event.inputType === 'insertText') {
            event.preventDefault();
            editor.textContent = event.data ?? '';
            document.querySelector('[data-testid="send-button"]').disabled = false;
          }
        });
        editor.addEventListener('paste', () => {
          window.__pasteCalls += 1;
        });
      </script></main>`;
    const result = await chatgptDriver.run({
      session,
      job: {
        id: "beforeinput-handled-fixture",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
      },
      prompt: promptText,
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(7_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    assert.equal(result.responseText, "BeforeInput OK");
    const stats = await session.evalJson<{
      insertReturned: boolean | null;
      deleteCalls: number;
      pasteCalls: number;
      sendClicks: number;
      submittedText: string;
    }>(
      `JSON.stringify({
        insertReturned: window.__insertReturned,
        deleteCalls: window.__deleteCalls || 0,
        pasteCalls: window.__pasteCalls || 0,
        sendClicks: window.__sendClicks || 0,
        submittedText: window.__submittedText || "",
      })`,
    );
    assert.equal(stats.insertReturned, false);
    assert.equal(stats.deleteCalls, 0);
    assert.equal(stats.pasteCalls, 0);
    assert.equal(stats.sendClicks, 1);
    assert.equal(stats.submittedText, promptText);
    assert.equal(
      normalizeChatGptComposerText(stats.submittedText),
      normalizeChatGptComposerText(promptText),
    );
  });
  await t.test("ChatGPT delivers >40 KB multiline UTF-8 prompt intact exactly once before clicking Send", async () => {
    const startMarker = "<<ORACLE_START_MARKER_9f2a>>";
    const endMarker = "<<ORACLE_END_MARKER_4c7b>>";
    const bodyLines: string[] = [];
    for (let i = 0; i < 1_200; i += 1) {
      bodyLines.push(`  line ${String(i).padStart(4, "0")}:  café — π — value  = ${i}`);
    }
    const largePrompt = [startMarker, ...bodyLines, endMarker].join("\n");
    assert.ok(largePrompt.length > 40_000, `expected >40 KB prompt, got ${largePrompt.length} chars`);

    session.html = `
      <main><form>
        <div id="prompt-textarea" contenteditable="true" role="textbox" style="min-height:40px;white-space:pre-wrap"></div>
        <button data-testid="send-button" disabled onclick="
          window.__sendClicks = (window.__sendClicks || 0) + 1;
          window.__submittedText = document.querySelector('#prompt-textarea').innerText;
          document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true));
        ">Send</button>
      </form>
      <div id="reply"></div>
      <template id="turn">
        <div data-turn-key="a-large"><h4>ChatGPT said:</h4><div class="markdown">Large Prompt OK</div><button aria-label="Copy"></button></div>
      </template>
      <script>
        document.querySelector('#prompt-textarea').addEventListener('input', () => {
          document.querySelector('[data-testid="send-button"]').disabled = false;
        });
      </script></main>`;
    const result = await chatgptDriver.run({
      session,
      job: {
        id: "large-40kb-prompt-fixture",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 5_000 },
      },
      prompt: largePrompt,
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(15_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    assert.equal(result.responseText, "Large Prompt OK");
    const stats = await session.evalJson<{ sendClicks: number; submittedText: string }>(
      `JSON.stringify({ sendClicks: window.__sendClicks || 0, submittedText: window.__submittedText || "" })`,
    );
    assert.equal(stats.sendClicks, 1);
    const canonicalSubmitted = stats.submittedText.replace(/\r\n?/g, "\n").replace(/\u00a0/g, " ");
    assert.equal(canonicalSubmitted, largePrompt);
    assert.equal(canonicalSubmitted.indexOf(startMarker), 0);
    assert.equal(canonicalSubmitted.lastIndexOf(startMarker), 0);
    assert.ok(canonicalSubmitted.indexOf(endMarker) > 40_000);
    assert.equal(canonicalSubmitted.indexOf(endMarker), canonicalSubmitted.lastIndexOf(endMarker));
    assert.equal(
      normalizeChatGptComposerText(stats.submittedText),
      normalizeChatGptComposerText(largePrompt),
    );
  });
  await t.test("ChatGPT fails safely when Send button is already enabled before insertion", async () => {
    const html = `
      <main><form>
        <div aria-label="Ask ChatGPT" contenteditable="true" role="textbox"></div>
        <button data-testid="send-button" onclick="window.__preEnabledClicks=(window.__preEnabledClicks||0)+1">Send</button>
      </form></main>`;
    let archiveDeleted = false;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "pre-enabled-send-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(7_000),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => { archiveDeleted = true; },
        onConversation: async () => {},
      }),
      /already enabled before prompt insertion/,
    );
    const clicks = await session.evalJson<number>("window.__preEnabledClicks || 0");
    assert.equal(clicks, 0);
    assert.equal(archiveDeleted, false);
  });
  await t.test("ChatGPT readiness gate blocks premature submission on aria-busy composer", async () => {
    const html = `
      <main><form aria-busy="true">
        <div aria-label="Ask ChatGPT" contenteditable="true" role="textbox"></div>
        <button data-testid="send-button" onclick="window.__busySendClicks=(window.__busySendClicks||0)+1">Send</button>
      </form></main>`;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "busy-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(2_500),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      }),
      /fresh composer|aborted|Timed out/i,
    );
    const clicks = await session.evalJson<number>("window.__busySendClicks || 0");
    assert.equal(clicks, 0);
  });
  await t.test("ChatGPT readiness gate fails on visible blocking dialog while composer remains present", async () => {
    const html = `
      <main>
        <div role="dialog" style="position:fixed;top:0;right:0;padding:8px">Rate limit exceeded. Try again later.</div>
        <form style="margin-top:80px">
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="window.__dlgBlockedClicks=(window.__dlgBlockedClicks||0)+1">Send</button>
        </form>
      </main>`;
    let archiveDeleted = false;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "blocking-dialog-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(3_500),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => { archiveDeleted = true; },
        onConversation: async () => {},
      }),
      /ChatGPT dialog blocked submission: Rate limit exceeded/,
    );
    const clicks = await session.evalJson<number>("window.__dlgBlockedClicks || 0");
    assert.equal(clicks, 0);
    assert.equal(archiveDeleted, false);
  });
  await t.test("ChatGPT readiness gate fails on challenge page while composer remains present", async () => {
    const html = `
      <main>
        <div role="alert">Verify you are human to continue.</div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="window.__challengeClicks=(window.__challengeClicks||0)+1">Send</button>
        </form>
      </main>`;
    let archiveDeleted = false;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "challenge-with-composer-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(3_500),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => { archiveDeleted = true; },
        onConversation: async () => {},
      }),
      /ChatGPT challenge blocked submission/,
    );
    const clicks = await session.evalJson<number>("window.__challengeClicks || 0");
    assert.equal(clicks, 0);
    assert.equal(archiveDeleted, false);
  });
  await t.test("ChatGPT readiness gate allows benign dialog that does not block composer", async () => {
    const html = `
      <main>
        <div role="dialog" style="position:fixed;top:0;right:0;padding:8px">Keyboard shortcuts help</div>
        <form style="margin-top:80px">
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true))">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
        <div id="reply"></div>
        <template id="turn">
          <div data-turn-key="a3"><h4>ChatGPT said:</h4><div class="markdown">Benign Dialog OK</div><button aria-label="Copy"></button></div>
        </template>
      </main>`;
    const result = await run("chatgpt", html, 2_000, 30);
    assert.equal(result.responseText, "Benign Dialog OK");
  });
  await t.test("ChatGPT readiness gate ignores matching text in unrelated sidebar or history content", async () => {
    const html = `
      <nav>
        <div data-testid="history-item-1">Verify you are human - debugging notes</div>
        <div data-testid="history-item-2">503 Service Unavailable root cause</div>
        <div data-testid="history-item-3">Rate limit exceeded retry policy</div>
      </nav>
      <main>
        <p>Recent conversation preview: temporarily unavailable error handling</p>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true))">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
        <div id="reply"></div>
        <template id="turn">
          <div data-turn-key="a4"><h4>ChatGPT said:</h4><div class="markdown">Sidebar Ignored OK</div><button aria-label="Copy"></button></div>
        </template>
      </main>`;
    const result = await run("chatgpt", html, 2_000, 30);
    assert.equal(result.responseText, "Sidebar Ignored OK");
  });
  await t.test("ChatGPT readiness gate fails on genuine rate limit alert while composer remains present", async () => {
    const html = `
      <main>
        <div role="alert">Rate limit exceeded. Too many requests.</div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="window.__rateLimitClicks=(window.__rateLimitClicks||0)+1">Send</button>
        </form>
      </main>`;
    let archiveDeleted = false;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "rate-limit-with-composer-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(3_500),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => { archiveDeleted = true; },
        onConversation: async () => {},
      }),
      /ChatGPT rate limit blocked submission/,
    );
    const clicks = await session.evalJson<number>("window.__rateLimitClicks || 0");
    assert.equal(clicks, 0);
    assert.equal(archiveDeleted, false);
  });
  await t.test("ChatGPT readiness gate ignores blocking dialog inside opacity-zero ancestor", async () => {
    const html = `
      <main>
        <div style="opacity:0;pointer-events:none">
          <div role="dialog" style="position:fixed;top:0;right:0;padding:8px">Rate limit exceeded. Try again later.</div>
        </div>
        <form style="margin-top:80px">
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true))">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
        <div id="reply"></div>
        <template id="turn">
          <div data-turn-key="a5"><h4>ChatGPT said:</h4><div class="markdown">Hidden Ancestor Dialog OK</div><button aria-label="Copy"></button></div>
        </template>
      </main>`;
    const result = await run("chatgpt", html, 2_000, 30);
    assert.equal(result.responseText, "Hidden Ancestor Dialog OK");
  });
  await t.test("ChatGPT readiness gate does not classify sidebar or history text as blocker when composer is absent", async () => {
    const html = `
      <nav>
        <div data-testid="history-item-1">Verify you are human</div>
        <div data-testid="history-item-2">Rate limit exceeded</div>
        <div data-testid="history-item-3">503 Service Unavailable</div>
      </nav>
      <main>
        <article>Earlier conversation discussing bad gateway errors</article>
        <p>Loading workspace...</p>
      </main>`;
    session.html = html;
    session.bypassAuthReadiness = true;
    try {
      await assert.rejects(
        chatgptDriver.run({
          session,
          job: {
            id: "absent-composer-sidebar-fixture",
            provider: "chatgpt",
            status: "running",
            phase: "awaiting_response",
            tier: "instant",
            cwd: root,
            promptPath: join(root, "prompt"),
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            responsePath: join(root, "response"),
            workerLogPath: join(root, "log"),
            artifactsDir: join(root, "artifacts"),
            artifacts: [],
            artifactsCapture: false,
            browserConfig: DEFAULT_ORACLE_CONFIG.browser,
            workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
          },
          prompt: "Test prompt",
          artifactsDir: join(root, "artifacts"),
          signal: AbortSignal.timeout(2_500),
          log: async () => {},
          onPhase: async () => {},
          onArchiveUploaded: async () => {},
          onConversation: async () => {},
        }),
        (err: unknown) => {
          const msg = err instanceof Error ? err.message : String(err);
          assert.doesNotMatch(msg, /challenge blocked|rate limit blocked|service outage blocked/i);
          assert.match(msg, /fresh composer|aborted|Timed out/i);
          return true;
        },
      );
    } finally {
      session.bypassAuthReadiness = false;
    }
  });
  await t.test("ChatGPT readiness gate ignores conversation message text outside article when composer is absent", async () => {
    const html = `
      <main>
        <div data-testid="conversation-turn-1">
          <div data-message-author-role="assistant">
            <p>Verify you are human</p>
            <p>Rate limit exceeded</p>
            <p>503 Service Unavailable</p>
          </div>
        </div>
        <p>Loading workspace...</p>
      </main>`;
    session.html = html;
    session.bypassAuthReadiness = true;
    const seenReasons: string[] = [];
    const origEvalJson = session.evalJson.bind(session);
    session.evalJson = async <T>(js: string, opts?: ExecOptions): Promise<T> => {
      const res = await origEvalJson<T>(js, opts);
      if (js.includes("readScopedPageText") && res && typeof res === "object" && "reason" in res) {
        seenReasons.push(String((res as { reason?: unknown }).reason));
      }
      return res;
    };
    try {
      await assert.rejects(
        chatgptDriver.run({
          session,
          job: {
            id: "absent-composer-message-fixture",
            provider: "chatgpt",
            status: "running",
            phase: "awaiting_response",
            tier: "instant",
            cwd: root,
            promptPath: join(root, "prompt"),
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            responsePath: join(root, "response"),
            workerLogPath: join(root, "log"),
            artifactsDir: join(root, "artifacts"),
            artifacts: [],
            artifactsCapture: false,
            browserConfig: DEFAULT_ORACLE_CONFIG.browser,
            workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
          },
          prompt: "Test prompt",
          artifactsDir: join(root, "artifacts"),
          signal: AbortSignal.timeout(2_500),
          log: async () => {},
          onPhase: async () => {},
          onArchiveUploaded: async () => {},
          onConversation: async () => {},
        }),
        (err: unknown) => {
          const msg = err instanceof Error ? err.message : String(err);
          assert.doesNotMatch(msg, /challenge blocked|rate limit blocked|service outage blocked/i);
          assert.match(msg, /fresh composer|aborted|Timed out/i);
          return true;
        },
      );
      assert.ok(seenReasons.length > 0 && seenReasons.every((r) => r === "composer_missing"), `expected composer_missing, got ${JSON.stringify(seenReasons)}`);
    } finally {
      session.evalJson = origEvalJson;
      session.bypassAuthReadiness = false;
    }
  });
  await t.test("ChatGPT readiness gate rejects genuine challenge interstitial when composer is absent", async () => {
    const html = `
      <main>
        <h1>Security check</h1>
        <p>Verify you are human to continue.</p>
      </main>`;
    session.html = html;
    session.bypassAuthReadiness = true;
    try {
      await assert.rejects(
        chatgptDriver.run({
          session,
          job: {
            id: "absent-composer-challenge-fixture",
            provider: "chatgpt",
            status: "running",
            phase: "awaiting_response",
            tier: "instant",
            cwd: root,
            promptPath: join(root, "prompt"),
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            responsePath: join(root, "response"),
            workerLogPath: join(root, "log"),
            artifactsDir: join(root, "artifacts"),
            artifacts: [],
            artifactsCapture: false,
            browserConfig: DEFAULT_ORACLE_CONFIG.browser,
            workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
          },
          prompt: "Test prompt",
          artifactsDir: join(root, "artifacts"),
          signal: AbortSignal.timeout(3_500),
          log: async () => {},
          onPhase: async () => {},
          onArchiveUploaded: async () => {},
          onConversation: async () => {},
        }),
        /ChatGPT challenge blocked submission/,
      );
    } finally {
      session.bypassAuthReadiness = false;
    }
  });
  await t.test("ChatGPT readiness gate rejects genuine outage interstitial when composer is absent", async () => {
    const html = `
      <main>
        <h1>503 Service Unavailable</h1>
        <p>ChatGPT is temporarily unavailable.</p>
      </main>`;
    session.html = html;
    session.bypassAuthReadiness = true;
    try {
      await assert.rejects(
        chatgptDriver.run({
          session,
          job: {
            id: "absent-composer-outage-fixture",
            provider: "chatgpt",
            status: "running",
            phase: "awaiting_response",
            tier: "instant",
            cwd: root,
            promptPath: join(root, "prompt"),
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            responsePath: join(root, "response"),
            workerLogPath: join(root, "log"),
            artifactsDir: join(root, "artifacts"),
            artifacts: [],
            artifactsCapture: false,
            browserConfig: DEFAULT_ORACLE_CONFIG.browser,
            workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 800 },
          },
          prompt: "Test prompt",
          artifactsDir: join(root, "artifacts"),
          signal: AbortSignal.timeout(3_500),
          log: async () => {},
          onPhase: async () => {},
          onArchiveUploaded: async () => {},
          onConversation: async () => {},
        }),
        /ChatGPT service outage blocked submission/,
      );
    } finally {
      session.bypassAuthReadiness = false;
    }
  });
  await t.test("ChatGPT post-send blocks when new turn and visible blocking alert coexist", async () => {
    const html = `
      <main>
        <div id="alert-box"></div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true));
            document.querySelector('#alert-box').innerHTML = '<div role=alert>503 Service Unavailable</div>';
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
        <div id="reply"></div>
        <template id="turn">
          <div data-turn-key="a-coexist"><h4>ChatGPT said:</h4><div class="markdown">Partial reply</div><button aria-label="Copy"></button></div>
        </template>
      </main>`;
    let archiveDeleted = false;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "coexist-turn-alert-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 1_500 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(5_000),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => { archiveDeleted = true; },
        onConversation: async () => {},
      }),
      /ChatGPT service outage blocked submission/,
    );
    assert.equal(archiveDeleted, false);
  });
  await t.test("ChatGPT post-send detects existing alert changing from benign to rate-limit without count increase", async () => {
    const html = `
      <main>
        <div id="live-alert" role="alert">Info: draft saved</div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            document.querySelector('#live-alert').textContent = 'Rate limit exceeded. Too many requests.';
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;
    let archiveDeleted = false;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "alert-inplace-change-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 1_500 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(5_000),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => { archiveDeleted = true; },
        onConversation: async () => {},
      }),
      /ChatGPT rate limit blocked submission/,
    );
    assert.equal(archiveDeleted, false);
  });
  await t.test("ChatGPT post-send detects existing dialog changing from benign to blocked without count increase", async () => {
    const html = `
      <main>
        <div id="live-dlg" role="dialog" style="position:fixed;top:0;right:0;padding:8px">Keyboard shortcuts</div>
        <form style="margin-top:80px">
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            document.querySelector('#live-dlg').textContent = 'Session expired. Please sign in to continue.';
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;
    let archiveDeleted = false;
    session.html = html;
    await assert.rejects(
      chatgptDriver.run({
        session,
        job: {
          id: "dialog-inplace-change-fixture",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 1_500 },
        },
        prompt: "Test prompt",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(5_000),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => { archiveDeleted = true; },
        onConversation: async () => {},
      }),
      /ChatGPT dialog blocked submission: Session expired/,
    );
    assert.equal(archiveDeleted, false);
  });
  await t.test("ChatGPT post-send ignores hidden blocking dialog on accepted submission", async () => {
    const html = `
      <main>
        <div id="hidden-wrap" style="opacity:0;pointer-events:none">
          <div id="hidden-dlg" role="dialog" style="position:fixed;top:0;right:0;padding:8px">Info</div>
        </div>
        <form style="margin-top:80px">
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            document.querySelector('#hidden-dlg').textContent = 'Rate limit exceeded. Too many requests.';
            document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true));
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
        <div id="reply"></div>
        <template id="turn">
          <div data-turn-key="a-hidden-dlg"><h4>ChatGPT said:</h4><div class="markdown">Accepted Despite Hidden Dialog</div><button aria-label="Copy"></button></div>
        </template>
      </main>`;
    let archiveDeleted = false;
    session.html = html;
    const result = await chatgptDriver.run({
      session,
      job: {
        id: "hidden-dialog-post-send-fixture",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_000 },
      },
      prompt: "Test prompt",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(5_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => { archiveDeleted = true; },
      onConversation: async () => {},
    });
    assert.equal(result.responseText, "Accepted Despite Hidden Dialog");
    assert.equal(archiveDeleted, true);
  });
  const runPostAcceptanceFixture = async (id: string, injectJs: string) => {
    const html = `
      <main>
        <form id="composer-form">
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            const stop = document.createElement('button');
            stop.setAttribute('data-testid', 'stop-button');
            stop.textContent = 'Stop';
            document.querySelector('#composer-form').appendChild(stop);
          ">Send</button>
        </form>
        <div id="reply"></div>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;
    let archiveAccepted = false;
    session.html = html;
    const origEvalRaw = session.evalRaw.bind(session);
    const started = Date.now();
    const runPromise = chatgptDriver.run({
      session,
      job: {
        id,
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 10_000 },
      },
      prompt: "Test prompt",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(5_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {
        archiveAccepted = true;
        await origEvalRaw(injectJs);
      },
      onConversation: async () => {},
    });
    return { runPromise, wasAccepted: () => archiveAccepted, elapsedMs: () => Date.now() - started };
  };
  await t.test("ChatGPT post-acceptance fails fast on all seven blocking signals", async () => {
    const cases: Array<{ name: string; injectJs: string; expected: RegExp }> = [
      {
        name: "context_full while generating",
        injectJs: `(() => {
          const aside = document.createElement('aside');
          aside.setAttribute('role', 'status');
          aside.textContent = 'Context window full';
          document.querySelector('#composer-form').appendChild(aside);
        })()`,
        expected: /ChatGPT conversation context full: Context window full/,
      },
      {
        name: "message_too_long with partial turn",
        injectJs: `(() => {
          document.querySelector('[data-testid="stop-button"]')?.remove();
          document.querySelector('#reply').innerHTML =
            '<div data-turn-key="a-mtl"><h4>ChatGPT said:</h4><div class="markdown">Partial answer</div><button aria-label="Copy"></button></div>';
          const alert = document.createElement('div');
          alert.setAttribute('role', 'alert');
          alert.textContent = 'The message you submitted was too long.';
          document.querySelector('main').appendChild(alert);
        })()`,
        expected: /ChatGPT message too long: The message you submitted was too long/,
      },
      {
        name: "challenge alert with partial turn",
        injectJs: `(() => {
          document.querySelector('[data-testid="stop-button"]')?.remove();
          document.querySelector('#reply').innerHTML =
            '<div data-turn-key="a-chal"><h4>ChatGPT said:</h4><div class="markdown">Partial answer</div><button aria-label="Copy"></button></div>';
          const alert = document.createElement('div');
          alert.setAttribute('role', 'alert');
          alert.textContent = 'Verify you are human to continue.';
          document.querySelector('main').appendChild(alert);
        })()`,
        expected: /ChatGPT challenge blocked response: Verify you are human/,
      },
      {
        name: "rate_limit alert with partial turn",
        injectJs: `(() => {
          document.querySelector('[data-testid="stop-button"]')?.remove();
          document.querySelector('#reply').innerHTML =
            '<div data-turn-key="a-rl"><h4>ChatGPT said:</h4><div class="markdown">Partial answer</div><button aria-label="Copy"></button></div>';
          const alert = document.createElement('div');
          alert.setAttribute('role', 'alert');
          alert.textContent = 'Rate limit exceeded. Too many requests.';
          document.querySelector('main').appendChild(alert);
        })()`,
        expected: /ChatGPT rate limit blocked response: Rate limit exceeded/,
      },
      {
        name: "service_outage in-turn error while generating",
        injectJs: `(() => {
          document.querySelector('#reply').innerHTML =
            '<div data-turn-key="a-outage"><h4>ChatGPT said:</h4><div class="markdown">Partial</div><div class="text-token-text-error">503 Service Unavailable</div></div>';
        })()`,
        expected: /ChatGPT service outage blocked response: 503 Service Unavailable/,
      },
      {
        name: "generic error_banner while generating",
        injectJs: `(() => {
          const alert = document.createElement('div');
          alert.setAttribute('role', 'alert');
          alert.textContent = 'Something went wrong. Please try again.';
          document.querySelector('main').appendChild(alert);
        })()`,
        expected: /ChatGPT error: Something went wrong/,
      },
      {
        name: "blocked dialog with partial turn",
        injectJs: `(() => {
          document.querySelector('[data-testid="stop-button"]')?.remove();
          document.querySelector('#reply').innerHTML =
            '<div data-turn-key="a-dlg"><h4>ChatGPT said:</h4><div class="markdown">Partial answer</div><button aria-label="Copy"></button></div>';
          const dlg = document.createElement('div');
          dlg.setAttribute('role', 'dialog');
          dlg.style.cssText = 'position:fixed;top:0;right:0;padding:8px';
          dlg.textContent = 'Session expired. Please sign in to continue.';
          document.querySelector('main').appendChild(dlg);
        })()`,
        expected: /ChatGPT dialog blocked response: Session expired/,
      },
    ];
    for (const [idx, c] of cases.entries()) {
      const { runPromise, wasAccepted, elapsedMs } = await runPostAcceptanceFixture(`post-accept-7-${idx}`, c.injectJs);
      await assert.rejects(runPromise, c.expected, c.name);
      assert.equal(wasAccepted(), true, `${c.name}: expected post-send acknowledgement before failure`);
      assert.ok(elapsedMs() < 4_500, `${c.name}: expected fast failure, took ${elapsedMs()}ms`);
    }
  });
  await t.test("ChatGPT post-acceptance fails fast on visible alertdialog blockers", async () => {
    const cases: Array<{ name: string; text: string; expected: RegExp }> = [
      {
        name: "auth-required alertdialog",
        text: "Session expired. Please sign in to continue.",
        expected: /ChatGPT dialog blocked response: Session expired/,
      },
      {
        name: "rate-limit alertdialog",
        text: "Rate limit exceeded. Too many requests.",
        expected: /ChatGPT rate limit blocked response: Rate limit exceeded/,
      },
    ];
    for (const [idx, c] of cases.entries()) {
      const injectJs = `(() => {
        const dlg = document.createElement('div');
        dlg.setAttribute('role', 'alertdialog');
        dlg.style.cssText = 'position:fixed;top:0;right:0;padding:8px';
        dlg.textContent = ${JSON.stringify(c.text)};
        document.querySelector('main').appendChild(dlg);
      })()`;
      const { runPromise, wasAccepted, elapsedMs } = await runPostAcceptanceFixture(`post-accept-alertdlg-${idx}`, injectJs);
      await assert.rejects(runPromise, c.expected, c.name);
      assert.equal(wasAccepted(), true, `${c.name}: expected post-send acknowledgement before failure`);
      assert.ok(elapsedMs() < 4_500, `${c.name}: expected fast failure, took ${elapsedMs()}ms`);
    }
  });
  await t.test("ChatGPT post-acceptance fails fast on visible challenge widget", async () => {
    const injectJs = `(() => {
      document.querySelector('[data-testid="stop-button"]')?.remove();
      document.querySelector('#reply').innerHTML =
        '<div data-turn-key="a-widget"><h4>ChatGPT said:</h4><div class="markdown">Partial answer</div><button aria-label="Copy"></button></div>';
      const widget = document.createElement('div');
      widget.className = 'cf-turnstile';
      widget.style.cssText = 'width:200px;height:60px';
      document.querySelector('main').appendChild(widget);
    })()`;
    const { runPromise, wasAccepted, elapsedMs } = await runPostAcceptanceFixture("post-accept-challenge-widget", injectJs);
    await assert.rejects(runPromise, /ChatGPT challenge blocked response: challenge interstitial/);
    assert.equal(wasAccepted(), true);
    assert.ok(elapsedMs() < 4_500, `expected fast failure, took ${elapsedMs()}ms`);
  });
  await t.test("ChatGPT post-acceptance ignores hidden notices, hidden widgets, and benign dialogs", async () => {
    const injectJs = `(() => {
      document.querySelector('[data-testid="stop-button"]')?.remove();
      document.querySelector('#reply').innerHTML =
        '<div data-turn-key="a-clean"><h4>ChatGPT said:</h4><div class="markdown">Clean Completion OK</div>' +
        '<div class="text-token-text-error" style="display:none">Something went wrong</div>' +
        '<button aria-label="Copy"></button></div>';
      const hiddenCtx = document.createElement('aside');
      hiddenCtx.setAttribute('role', 'status');
      hiddenCtx.style.display = 'none';
      hiddenCtx.textContent = 'Context window full';
      document.querySelector('#composer-form').appendChild(hiddenCtx);

      const hiddenWrap = document.createElement('div');
      hiddenWrap.style.opacity = '0';
      hiddenWrap.innerHTML =
        '<div role="alert">Rate limit exceeded. Too many requests.</div>' +
        '<div class="cf-turnstile" style="width:200px;height:60px"></div>';
      document.querySelector('main').appendChild(hiddenWrap);

      const hiddenAlertDlg = document.createElement('div');
      hiddenAlertDlg.setAttribute('role', 'alertdialog');
      hiddenAlertDlg.style.visibility = 'hidden';
      hiddenAlertDlg.textContent = 'Session expired. Please sign in to continue.';
      document.querySelector('main').appendChild(hiddenAlertDlg);

      const benignDlg = document.createElement('div');
      benignDlg.setAttribute('role', 'dialog');
      benignDlg.style.cssText = 'position:fixed;top:0;right:0;padding:8px';
      benignDlg.textContent = 'Keyboard shortcuts';
      document.querySelector('main').appendChild(benignDlg);
    })()`;
    const { runPromise, wasAccepted } = await runPostAcceptanceFixture("post-accept-benign-hidden", injectJs);
    const result = await runPromise;
    assert.equal(wasAccepted(), true);
    assert.equal(result.responseText, "Clean Completion OK");
  });
  await t.test("ChatGPT readiness gate ignores role=dialog nested inside conversation message container", async () => {
    const html = `
      <main>
        <div data-testid="conversation-turn-1">
          <div data-message-author-role="assistant">
            <div role="dialog" style="padding:8px">Rate limit exceeded. Too many requests.</div>
          </div>
        </div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true))">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
        <div id="reply"></div>
        <template id="turn">
          <div data-turn-key="a-conv-dlg"><h4>ChatGPT said:</h4><div class="markdown">Conversation Dialog Ignored OK</div><button aria-label="Copy"></button></div>
        </template>
      </main>`;
    const result = await run("chatgpt", html, 2_000, 30);
    assert.equal(result.responseText, "Conversation Dialog Ignored OK");
  });
  await t.test("ChatGPT submits successfully with visible fixed-position composer and Send button", async () => {
    const html = `
      <main>
        <div id="reply"></div>
        <form style="position:fixed;bottom:16px;left:16px;right:16px;display:flex;gap:8px;padding:8px">
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="position:fixed;bottom:16px;left:16px;width:240px;height:40px"></div>
          <button data-testid="send-button" disabled style="position:fixed;bottom:16px;left:270px;width:80px;height:40px"
            onclick="document.querySelector('#reply').append(document.querySelector('#turn').content.cloneNode(true))">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
        <template id="turn">
          <div data-turn-key="a-fixed-composer"><h4>ChatGPT said:</h4><div class="markdown">Fixed Composer OK</div><button aria-label="Copy"></button></div>
        </template>
      </main>`;
    const result = await run("chatgpt", html, 2_000, 30);
    assert.equal(result.responseText, "Fixed Composer OK");
  });
  await t.test("ChatGPT follow-up fails safely on pre-existing visible rate-limit alert without clicking Send", async () => {
    const html = `
      <main>
        <div role="alert">Rate limit exceeded. Too many requests.</div>
        <div data-turn-key="u1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="window.__preAlertClicks=(window.__preAlertClicks||0)+1">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;
    let archiveDeleted = false;
    let hydrationPolls = 0;
    const origEvalJson = session.evalJson.bind(session);
    session.html = html;
    session.evalJson = async <T>(js: string, opts?: ExecOptions): Promise<T> => {
      if (js.includes("Loading ChatGPT conversation")) {
        hydrationPolls += 1;
        return { loading: hydrationPolls === 1, hasTurns: true } as T;
      }
      return origEvalJson<T>(js, opts);
    };
    try {
      await assert.rejects(
        chatgptDriver.run({
          session,
          job: {
            id: "followup-pre-alert-fixture",
            provider: "chatgpt",
            status: "running",
            phase: "awaiting_response",
            tier: "instant",
            chatUrl: "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60",
            cwd: root,
            promptPath: join(root, "prompt"),
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            responsePath: join(root, "response"),
            workerLogPath: join(root, "log"),
            artifactsDir: join(root, "artifacts"),
            artifacts: [],
            artifactsCapture: false,
            browserConfig: DEFAULT_ORACLE_CONFIG.browser,
            workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 1_500 },
          },
          prompt: "Follow-up prompt",
          artifactsDir: join(root, "artifacts"),
          signal: AbortSignal.timeout(5_000),
          log: async () => {},
          onPhase: async () => {},
          onArchiveUploaded: async () => { archiveDeleted = true; },
          onConversation: async () => {},
        }),
        /ChatGPT rate limit blocked submission/,
      );
      const clicks = await origEvalJson<number>("window.__preAlertClicks || 0");
      assert.equal(clicks, 0);
      assert.equal(archiveDeleted, false);
    } finally {
      session.evalJson = origEvalJson;
    }
  });
  await t.test("ChatGPT follow-up fails safely on pre-existing blocked dialog without clicking Send", async () => {
    const html = `
      <main>
        <div role="dialog" style="position:fixed;top:0;right:0;padding:8px">Session expired. Please sign in to continue.</div>
        <div data-turn-key="u1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>
        <form style="margin-top:80px">
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="window.__preDlgClicks=(window.__preDlgClicks||0)+1">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;
    let archiveDeleted = false;
    let hydrationPolls = 0;
    const origEvalJson = session.evalJson.bind(session);
    session.html = html;
    session.evalJson = async <T>(js: string, opts?: ExecOptions): Promise<T> => {
      if (js.includes("Loading ChatGPT conversation")) {
        hydrationPolls += 1;
        return { loading: hydrationPolls === 1, hasTurns: true } as T;
      }
      return origEvalJson<T>(js, opts);
    };
    try {
      await assert.rejects(
        chatgptDriver.run({
          session,
          job: {
            id: "followup-pre-dialog-fixture",
            provider: "chatgpt",
            status: "running",
            phase: "awaiting_response",
            tier: "instant",
            chatUrl: "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60",
            cwd: root,
            promptPath: join(root, "prompt"),
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            responsePath: join(root, "response"),
            workerLogPath: join(root, "log"),
            artifactsDir: join(root, "artifacts"),
            artifacts: [],
            artifactsCapture: false,
            browserConfig: DEFAULT_ORACLE_CONFIG.browser,
            workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 1_500 },
          },
          prompt: "Follow-up prompt",
          artifactsDir: join(root, "artifacts"),
          signal: AbortSignal.timeout(5_000),
          log: async () => {},
          onPhase: async () => {},
          onArchiveUploaded: async () => { archiveDeleted = true; },
          onConversation: async () => {},
        }),
        /ChatGPT dialog blocked submission: Session expired/,
      );
      const clicks = await origEvalJson<number>("window.__preDlgClicks || 0");
      assert.equal(clicks, 0);
      assert.equal(archiveDeleted, false);
    } finally {
      session.evalJson = origEvalJson;
    }
  });
  await t.test("Task 3 Path 1: spinner -> historical turns mount -> composer ready -> send -> new response", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    const convId = "6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    const html = `
      <main>
        <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
        <div id="turns"></div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a2');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Follow-up New Answer</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#turns').appendChild(div);
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
          setTimeout(() => {
            document.querySelector('#loader').remove();
            document.querySelector('#turns').innerHTML =
              '<div data-turn-key="u1" data-message-author-role="user">Prior user question</div>' +
              '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Historical Answer</div><button aria-label="Copy"></button></div>';
          }, 450);
        </script>
      </main>`;
    let archiveDeleted = false;
    const logs: string[] = [];
    session.html = html;
    const result = await chatgptDriver.run({
      session,
      job: {
        id: "t3-path1-happy",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        chatUrl: convUrl,
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
      },
      prompt: "Follow-up question",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(8_000),
      log: async (line) => { logs.push(line); },
      onPhase: async () => {},
      onArchiveUploaded: async () => { archiveDeleted = true; },
      onConversation: async () => {},
    });
    assert.ok(logs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)), "expected Path 1 to observe loading indicator");
    assert.equal(result.responseText, "Follow-up New Answer");
    assert.equal(result.chatUrl, convUrl);
    assert.equal(result.conversationId, convId);
    assert.equal(archiveDeleted, true);
  });
  await t.test("Task 3 Path 1: waits when historical turns mount after spinner disappears", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    const html = `
      <main>
        <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
        <div id="turns"></div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            window.__sendHappenedAfterLateTurns =
              Boolean(document.querySelector('[data-turn-key=a1]')) &&
              Boolean(document.querySelector('[data-turn-key=a2]'));
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a3');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Fresh Reply After Late Hydration</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#turns').appendChild(div);
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;
    const logs: string[] = [];
    let hydrationPolls = 0;
    let sawLoadingTrue = false;
    let nonLoadingEmptyPolls = 0;
    let injectedFirstLateTurn = false;
    let injectedSecondLateTurn = false;
    let capturedBaseline: { headingCount?: number; lastTurnKey?: string } | undefined;
    const origEvalJson = session.evalJson.bind(session);
    const origEvalRaw = session.evalRaw.bind(session);
    session.html = html;
    session.evalJson = async <T>(js: string, opts?: ExecOptions): Promise<T> => {
      const res = await origEvalJson<T>(js, opts);
      if (js.includes("Loading ChatGPT conversation")) {
        hydrationPolls += 1;
        const snap = res as { loading?: boolean; hasTurns?: boolean } | null;
        if (snap?.loading) {
          sawLoadingTrue = true;
          await origEvalRaw("document.querySelector('#loader')?.remove()", opts);
        } else if (sawLoadingTrue && !snap?.hasTurns) {
          nonLoadingEmptyPolls += 1;
          // Inject a1 only after 3 non-loading empty polls (past old Path 1's 2-poll exit).
          if (nonLoadingEmptyPolls === 3) {
            injectedFirstLateTurn = true;
            await origEvalRaw(
              `document.querySelector('#turns').innerHTML = '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Late Historical Turn 1</div><button aria-label="Copy"></button></div>'`,
              opts,
            );
          }
        } else if (injectedFirstLateTurn && snap?.hasTurns && !injectedSecondLateTurn) {
          // Mutate turnSignature once after a1 is observed to prove Path 1 resets quiet polls.
          injectedSecondLateTurn = true;
          await origEvalRaw(
            `(() => {
              const div = document.createElement('div');
              div.setAttribute('data-turn-key', 'a2');
              div.innerHTML = '<h4>ChatGPT said:</h4><div class="markdown">Late Historical Turn 2</div><button aria-label="Copy"></button>';
              document.querySelector('#turns').appendChild(div);
            })()`,
            opts,
          );
        }
      } else if (js.includes("headingCount") && js.includes("lastTurnKey") && !js.includes("latestArtifactCount")) {
        capturedBaseline = res as { headingCount?: number; lastTurnKey?: string };
      }
      return res;
    };
    try {
      const result = await chatgptDriver.run({
        session,
        job: {
          id: "t3-path1-late-turns",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          chatUrl: convUrl,
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
        },
        prompt: "Follow-up after late turns",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(10_000),
        log: async (line) => { logs.push(line); },
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      });
      assert.ok(logs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)), "expected Path 1 to observe loading indicator");
      assert.equal(sawLoadingTrue, true);
      assert.equal(nonLoadingEmptyPolls, 3);
      assert.equal(injectedFirstLateTurn, true);
      assert.equal(injectedSecondLateTurn, true);
      assert.ok(hydrationPolls >= 7, `expected >=7 hydration polls (loading + 3 empty + a1 + a2 reset + a2 stable), got ${hydrationPolls}`);
      assert.equal(capturedBaseline?.headingCount, 2, "expected both late historical turns in baseline");
      assert.equal(capturedBaseline?.lastTurnKey, "a2", "expected lastTurnKey=a2 in baseline");
      const sendAfterLate = await origEvalJson<boolean>("Boolean(window.__sendHappenedAfterLateTurns)");
      assert.equal(sendAfterLate, true);
      assert.equal(result.responseText, "Fresh Reply After Late Hydration");
    } finally {
      session.evalJson = origEvalJson;
    }
  });
  await t.test("Task 3 Path 1: fails without clicking Send when no turns mount, and ignores hidden loading indicator", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    let archiveDeleted = false;
    const logs: string[] = [];
    let sawLoadingTrue = false;
    let nonLoadingEmptyPolls = 0;
    const controller = new AbortController();
    const origEvalJson = session.evalJson.bind(session);
    const origEvalRaw = session.evalRaw.bind(session);
    session.html = `
      <main>
        <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
        <div id="turns"></div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="window.__noTurnsClicks=(window.__noTurnsClicks||0)+1">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;
    session.evalJson = async <T>(js: string, opts?: ExecOptions): Promise<T> => {
      const res = await origEvalJson<T>(js, opts);
      if (js.includes("Loading ChatGPT conversation")) {
        const snap = res as { loading?: boolean; hasTurns?: boolean } | null;
        if (snap?.loading && !sawLoadingTrue) {
          sawLoadingTrue = true;
          await origEvalRaw("document.querySelector('#loader')?.remove()", opts);
        } else if (sawLoadingTrue && !snap?.hasTurns) {
          nonLoadingEmptyPolls += 1;
          // Abort only after 3 empty post-loading polls (strictly past old Path 1's 2-poll exit).
          if (nonLoadingEmptyPolls >= 3) {
            controller.abort(new Error("aborted after 3 empty post-loading polls"));
          }
        }
      }
      return res;
    };
    try {
      await assert.rejects(
        chatgptDriver.run({
          session,
          job: {
            id: "t3-path1-no-turns",
            provider: "chatgpt",
            status: "running",
            phase: "awaiting_response",
            tier: "instant",
            chatUrl: convUrl,
            cwd: root,
            promptPath: join(root, "prompt"),
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            responsePath: join(root, "response"),
            workerLogPath: join(root, "log"),
            artifactsDir: join(root, "artifacts"),
            artifacts: [],
            artifactsCapture: false,
            browserConfig: DEFAULT_ORACLE_CONFIG.browser,
            workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 1_500 },
          },
          prompt: "Should not send",
          artifactsDir: join(root, "artifacts"),
          signal: AbortSignal.any([controller.signal, AbortSignal.timeout(8_000)]),
          log: async (line) => { logs.push(line); },
          onPhase: async () => {},
          onArchiveUploaded: async () => { archiveDeleted = true; },
          onConversation: async () => {},
        }),
        /hydration|aborted|Timed out/i,
      );
      assert.ok(logs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)), "expected Path 1 to observe loading indicator");
      assert.equal(sawLoadingTrue, true);
      assert.ok(nonLoadingEmptyPolls >= 3, `expected >=3 empty post-loading polls, got ${nonLoadingEmptyPolls}`);
      assert.equal(await origEvalJson<number>("window.__noTurnsClicks || 0"), 0);
      assert.equal(archiveDeleted, false);
    } finally {
      session.evalJson = origEvalJson;
    }

    const hiddenLogs: string[] = [];
    session.html = `
      <main>
        <div aria-label="Loading ChatGPT conversation" style="display:none">Hidden stale loader</div>
        <div id="turns">
          <div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Prior Turn</div><button aria-label="Copy"></button></div>
        </div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a2');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Hidden Loader Ignored</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#turns').appendChild(div);
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;
    const result = await chatgptDriver.run({
      session,
      job: {
        id: "t3-path1-hidden-loader",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        chatUrl: convUrl,
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
      },
      prompt: "Hidden loader follow-up",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(6_000),
      log: async (line) => { hiddenLogs.push(line); },
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    assert.equal(
      hiddenLogs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)),
      false,
      "hidden loading indicator must be ignored",
    );
    assert.equal(result.responseText, "Hidden Loader Ignored");
  });
  await t.test("Task 3 Path 1: blocking signals during hydration fail promptly with Task 1 precedence", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    const cases: Array<{ name: string; blockerHtml: string; expected: RegExp }> = [
      {
        name: "challenge widget",
        blockerHtml: '<div id="cf-challenge-running">Checking your browser</div>',
        expected: /ChatGPT challenge blocked submission/,
      },
      {
        name: "whitespace-only turnstile widget",
        blockerHtml: '<div class="cf-turnstile" style="width:200px;height:60px">   </div>',
        expected: /ChatGPT challenge blocked submission: challenge interstitial/,
      },
      {
        name: "whitespace-only cloudflare challenge iframe",
        blockerHtml: '<iframe srcdoc="" src="about:blank#challenges.cloudflare.com" style="width:300px;height:65px">\n  </iframe>',
        expected: /ChatGPT challenge blocked submission: challenge interstitial/,
      },
      {
        name: "rate limit alert",
        blockerHtml: '<div role="alert">Rate limit exceeded. Too many requests.</div>',
        expected: /ChatGPT rate limit blocked submission/,
      },
      {
        name: "auth alertdialog",
        blockerHtml: '<div role="alertdialog" style="position:fixed;top:0;right:0;padding:8px">Session expired. Please sign in to continue.</div>',
        expected: /ChatGPT dialog blocked submission: Session expired/,
      },
      {
        name: "context_full beats rate_limit",
        blockerHtml:
          '<div role="alert">Rate limit exceeded. Too many requests.</div>' +
          '<aside role="status">This conversation has reached its maximum length</aside>',
        expected: /ChatGPT conversation context full/,
      },
    ];
    for (const [idx, c] of cases.entries()) {
      let archiveDeleted = false;
      const startedAt = Date.now();
      session.html = `
        <main>
          <div aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
          <form>
            ${c.blockerHtml}
            <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
            <button data-testid="send-button" disabled onclick="window.__hydBlockClicks=(window.__hydBlockClicks||0)+1">Send</button>
          </form>
        </main>`;
      await assert.rejects(
        chatgptDriver.run({
          session,
          job: {
            id: `t3-hyd-block-${idx}`,
            provider: "chatgpt",
            status: "running",
            phase: "awaiting_response",
            tier: "instant",
            chatUrl: convUrl,
            cwd: root,
            promptPath: join(root, "prompt"),
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            responsePath: join(root, "response"),
            workerLogPath: join(root, "log"),
            artifactsDir: join(root, "artifacts"),
            artifacts: [],
            artifactsCapture: false,
            browserConfig: DEFAULT_ORACLE_CONFIG.browser,
            workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 1_500 },
          },
          prompt: "Blocked during hydration",
          artifactsDir: join(root, "artifacts"),
          signal: AbortSignal.timeout(3_500),
          log: async () => {},
          onPhase: async () => {},
          onArchiveUploaded: async () => { archiveDeleted = true; },
          onConversation: async () => {},
        }),
        c.expected,
        c.name,
      );
      assert.ok(Date.now() - startedAt < 3_000, `${c.name} should fail fast`);
      assert.equal(await session.evalJson<number>("window.__hydBlockClicks || 0"), 0, c.name);
      assert.equal(archiveDeleted, false, c.name);
    }
  });
  await t.test("Task 3 Path 2: already-hydrated conversation completes promptly under 6s", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    session.html = `
      <main>
        <div id="turns">
          <div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Existing Turn</div><button aria-label="Copy"></button></div>
        </div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a2');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Prompt Path 2 Reply</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#turns').appendChild(div);
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;
    const startedAt = Date.now();
    const result = await chatgptDriver.run({
      session,
      job: {
        id: "t3-path2-prompt",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        chatUrl: convUrl,
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
      },
      prompt: "Already hydrated",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(7_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    const elapsedMs = Date.now() - startedAt;
    assert.ok(elapsedMs < 6_000, `expected <6000ms, got ${elapsedMs}ms`);
    assert.equal(result.responseText, "Prompt Path 2 Reply");
    assert.equal(result.chatUrl, convUrl);
  });
  await t.test("Task 3 Path 2: turnSignature change resets quiet window", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    session.html = `
      <main>
        <div id="turns">
          <div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">First Historical</div><button aria-label="Copy"></button></div>
        </div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            window.__sentAt = performance.now();
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a3');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Reply After Mutation</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#turns').appendChild(div);
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
          setTimeout(() => {
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a2');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class="markdown">Second Historical Turn</div><button aria-label="Copy"></button>';
            document.querySelector('#turns').appendChild(div);
            window.__mutatedAt = performance.now();
          }, 1100);
        </script>
      </main>`;
    const result = await chatgptDriver.run({
      session,
      job: {
        id: "t3-path2-sig-reset",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        chatUrl: convUrl,
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 3_000 },
      },
      prompt: "Wait for signature reset",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(10_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    const timing = await session.evalJson<{ mutatedAt: number; sentAt: number }>(
      "({ mutatedAt: window.__mutatedAt || 0, sentAt: window.__sentAt || 0 })",
    );
    assert.ok(timing.mutatedAt > 0 && timing.sentAt - timing.mutatedAt >= 1_900, `expected >=1900ms reset, got ${timing.sentAt - timing.mutatedAt}ms`);
    assert.equal(result.responseText, "Reply After Mutation");
  });
  await t.test("Task 3 Path 2: loading reappearance resets quiet window", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    session.html = `
      <main>
        <div id="loader-slot"></div>
        <div id="turns">
          <div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Initial Turn</div><button aria-label="Copy"></button></div>
        </div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            window.__sentAt = performance.now();
            window.__sentWhileLoading = Boolean(document.querySelector('[aria-label=\\'Loading ChatGPT conversation\\']'));
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a3');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Reply After Reload</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#turns').appendChild(div);
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
          setTimeout(() => {
            document.querySelector('#loader-slot').innerHTML =
              '<div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Reloading...</div>';
          }, 1000);
          setTimeout(() => {
            document.querySelector('#loader-slot').innerHTML = '';
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a2');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class="markdown">Reloaded Historical Turn</div><button aria-label="Copy"></button>';
            document.querySelector('#turns').appendChild(div);
            window.__loadingHiddenAt = performance.now();
          }, 2200);
        </script>
      </main>`;
    const result = await chatgptDriver.run({
      session,
      job: {
        id: "t3-path2-loader-reset",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        chatUrl: convUrl,
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 3_000 },
      },
      prompt: "Wait for reload reset",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(10_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    const timing = await session.evalJson<{ loadingHiddenAt: number; sentAt: number; sentWhileLoading: boolean }>(
      "({ loadingHiddenAt: window.__loadingHiddenAt || 0, sentAt: window.__sentAt || 0, sentWhileLoading: Boolean(window.__sentWhileLoading) })",
    );
    assert.equal(timing.sentWhileLoading, false);
    assert.ok(timing.loadingHiddenAt > 0 && timing.sentAt > timing.loadingHiddenAt);
    assert.equal(result.responseText, "Reply After Reload");
  });
  await t.test("Task 3 Path 2: loss of turns resets quiet window", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    session.html = `
      <main>
        <div id="turns">
          <div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Initial Turn</div><button aria-label="Copy"></button></div>
        </div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            window.__sentAt = performance.now();
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a3');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Reply After Restore</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#turns').appendChild(div);
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
          setTimeout(() => {
            document.querySelector('#turns').innerHTML = '';
          }, 1000);
          setTimeout(() => {
            document.querySelector('#turns').innerHTML =
              '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Initial Turn</div><button aria-label="Copy"></button></div>' +
              '<div data-turn-key="a2"><h4>ChatGPT said:</h4><div class="markdown">Restored Historical</div><button aria-label="Copy"></button></div>';
            window.__restoredAt = performance.now();
          }, 1600);
        </script>
      </main>`;
    const result = await chatgptDriver.run({
      session,
      job: {
        id: "t3-path2-loss-reset",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        chatUrl: convUrl,
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 3_000 },
      },
      prompt: "Wait for turns restore",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(10_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    const timing = await session.evalJson<{ restoredAt: number; sentAt: number }>(
      "({ restoredAt: window.__restoredAt || 0, sentAt: window.__sentAt || 0 })",
    );
    assert.ok(timing.restoredAt > 0 && timing.sentAt - timing.restoredAt >= 1_900, `expected >=1900ms reset, got ${timing.sentAt - timing.restoredAt}ms`);
    assert.equal(result.responseText, "Reply After Restore");
  });
  await t.test("Task 3 composer readiness: delayed follow-up composer, readOnly, busy, obscured, and off-viewport", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    const observeReadiness = async <T>(fn: (logs: string[]) => Promise<T>) => {
      const seenReasons: string[] = [];
      let hydrationCalls = 0;
      let readinessCalls = 0;
      const logs: string[] = [];
      const origEvalJson = session.evalJson.bind(session);
      session.evalJson = async <R>(js: string, opts?: ExecOptions): Promise<R> => {
        const res = await origEvalJson<R>(js, opts);
        if (js.includes("Loading ChatGPT conversation")) hydrationCalls += 1;
        if (js.includes("controls_not_ready")) {
          readinessCalls += 1;
          const r = (res as { reason?: string } | null)?.reason;
          if (typeof r === "string") seenReasons.push(r);
        }
        return res;
      };
      try {
        const value = await fn(logs);
        return { value, seenReasons, hydrationCalls, readinessCalls, logs };
      } finally {
        session.evalJson = origEvalJson;
      }
    };
    const runFollowUp = (id: string, html: string, timeoutMs = 8_000, log?: (line: string) => Promise<void>) => {
      session.html = html;
      return chatgptDriver.run({
        session,
        job: {
          id,
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          chatUrl: convUrl,
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
        },
        prompt: "Follow-up readiness check",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(timeoutMs),
        log: log ?? (async () => {}),
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      });
    };

    // 1. Delayed follow-up composer mounts after hydration spinner finishes.
    session.bypassAuthReadiness = true;
    try {
      const delayed = await observeReadiness((logs) =>
        runFollowUp(
          "t3-fu-delayed",
          `<main>
            <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
            <div id="turns"></div>
            <div id="form-slot"></div>
            <script>
              setTimeout(() => {
                document.querySelector('#loader').remove();
                document.querySelector('#turns').innerHTML =
                  '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
              }, 450);
              setTimeout(() => {
                document.querySelector('#form-slot').innerHTML =
                  '<form><div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>' +
                  '<button data-testid="send-button" disabled>Send</button></form>';
                document.querySelector('#prompt-textarea').addEventListener('input', () => {
                  document.querySelector('[data-testid="send-button"]').disabled = false;
                });
                document.querySelector('[data-testid="send-button"]').addEventListener('click', () => {
                  const div = document.createElement('div');
                  div.setAttribute('data-turn-key', 'a2');
                  div.innerHTML = '<h4>ChatGPT said:</h4><div class="markdown">Delayed Composer Ready</div><button aria-label="Copy"></button>';
                  document.querySelector('#turns').appendChild(div);
                });
              }, 2200);
            </script>
          </main>`,
          8_000,
          async (line) => { logs.push(line); },
        ),
      );
      assert.ok(delayed.logs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)));
      assert.ok(delayed.seenReasons.includes("composer_missing"), `expected composer_missing, got ${JSON.stringify(delayed.seenReasons)}`);
      assert.equal(delayed.value.responseText, "Delayed Composer Ready");
    } finally {
      session.bypassAuthReadiness = false;
    }

    // 2. Read-only textarea clears AFTER hydration -> observed by waitForComposerReady(); permanent aria-readonly fails without clicking Send.
    const readonlyCleared = await observeReadiness((logs) =>
      runFollowUp(
        "t3-fu-readonly-clear",
        `<main>
          <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
          <div id="turns"></div>
          <form>
            <textarea id="prompt-textarea" readonly style="height:40px;width:240px"></textarea>
            <button data-testid="send-button" disabled onclick="
              window.__roWasReadonly = document.querySelector('#prompt-textarea').readOnly;
              const div = document.createElement('div');
              div.setAttribute('data-turn-key', 'a2');
              div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Readonly Cleared OK</div><button aria-label=\\'Copy\\'></button>';
              document.querySelector('#turns').appendChild(div);
            ">Send</button>
          </form>
          <script>
            document.querySelector('#prompt-textarea').addEventListener('input', () => {
              document.querySelector('[data-testid="send-button"]').disabled = false;
            });
            setTimeout(() => {
              document.querySelector('#loader').remove();
              document.querySelector('#turns').innerHTML =
                '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
            }, 450);
            setTimeout(() => { document.querySelector('#prompt-textarea').readOnly = false; }, 2300);
          </script>
        </main>`,
        8_000,
        async (line) => { logs.push(line); },
      ),
    );
    assert.ok(readonlyCleared.logs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)));
    assert.ok(readonlyCleared.seenReasons.includes("composer_readonly"), `expected composer_readonly, got ${JSON.stringify(readonlyCleared.seenReasons)}`);
    assert.equal(readonlyCleared.value.responseText, "Readonly Cleared OK");
    assert.equal(await session.evalJson<boolean>("Boolean(window.__roWasReadonly)"), false);

    const permRo = await observeReadiness(async () => {
      await assert.rejects(
        runFollowUp(
          "t3-fu-aria-readonly-perm",
          `<main>
            <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
            <div id="turns"></div>
            <form>
              <div id="prompt-textarea" contenteditable="true" role="textbox" aria-readonly="true" style="height:40px"></div>
              <button data-testid="send-button" disabled onclick="window.__permRoClicks=(window.__permRoClicks||0)+1">Send</button>
            </form>
            <script>
              document.querySelector('#prompt-textarea').addEventListener('input', () => {
                document.querySelector('[data-testid="send-button"]').disabled = false;
              });
              setTimeout(() => {
                document.querySelector('#loader').remove();
                document.querySelector('#turns').innerHTML =
                  '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
              }, 450);
            </script>
          </main>`,
          3_500,
        ),
        /follow-up composer|aborted|Timed out/i,
      );
    });
    assert.ok(permRo.seenReasons.includes("composer_readonly"), `expected composer_readonly, got ${JSON.stringify(permRo.seenReasons)}`);
    assert.equal(await session.evalJson<number>("window.__permRoClicks || 0"), 0);

    // 3a. Busy directly on composer itself (aria-busy="true") clears AFTER hydration.
    const busySelf = await observeReadiness((logs) =>
      runFollowUp(
        "t3-fu-busy-self",
        `<main>
          <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
          <div id="turns"></div>
          <form>
            <div id="prompt-textarea" contenteditable="true" role="textbox" aria-busy="true" style="height:40px"></div>
            <button data-testid="send-button" disabled onclick="
              window.__sendWhileBusySelf = document.querySelector('#prompt-textarea').getAttribute('aria-busy') === 'true';
              const div = document.createElement('div');
              div.setAttribute('data-turn-key', 'a2');
              div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Busy Self Cleared OK</div><button aria-label=\\'Copy\\'></button>';
              document.querySelector('#turns').appendChild(div);
            ">Send</button>
          </form>
          <script>
            document.querySelector('#prompt-textarea').addEventListener('input', () => {
              document.querySelector('[data-testid="send-button"]').disabled = false;
            });
            setTimeout(() => {
              document.querySelector('#loader').remove();
              document.querySelector('#turns').innerHTML =
                '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
            }, 450);
            setTimeout(() => { document.querySelector('#prompt-textarea').removeAttribute('aria-busy'); }, 2300);
          </script>
        </main>`,
        8_000,
        async (line) => { logs.push(line); },
      ),
    );
    assert.ok(busySelf.logs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)));
    assert.ok(busySelf.seenReasons.includes("composer_busy"), `expected composer_busy (self), got ${JSON.stringify(busySelf.seenReasons)}`);
    assert.equal(busySelf.value.responseText, "Busy Self Cleared OK");
    assert.equal(await session.evalJson<boolean>("Boolean(window.__sendWhileBusySelf)"), false);

    // 3b. Busy on inner ancestor (data-model-picker-pending="true") clears AFTER hydration.
    const busyAncestor = await observeReadiness((logs) =>
      runFollowUp(
        "t3-fu-busy-ancestor",
        `<main>
          <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
          <div id="turns"></div>
          <form>
            <div id="inner-wrap" data-model-picker-pending="true">
              <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
            </div>
            <button data-testid="send-button" disabled onclick="
              window.__sendWhileBusyAncestor = document.querySelector('#inner-wrap').hasAttribute('data-model-picker-pending');
              const div = document.createElement('div');
              div.setAttribute('data-turn-key', 'a2');
              div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Busy Ancestor Cleared OK</div><button aria-label=\\'Copy\\'></button>';
              document.querySelector('#turns').appendChild(div);
            ">Send</button>
          </form>
          <script>
            document.querySelector('#prompt-textarea').addEventListener('input', () => {
              document.querySelector('[data-testid="send-button"]').disabled = false;
            });
            setTimeout(() => {
              document.querySelector('#loader').remove();
              document.querySelector('#turns').innerHTML =
                '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
            }, 450);
            setTimeout(() => { document.querySelector('#inner-wrap').removeAttribute('data-model-picker-pending'); }, 2300);
          </script>
        </main>`,
        8_000,
        async (line) => { logs.push(line); },
      ),
    );
    assert.ok(busyAncestor.logs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)));
    assert.ok(busyAncestor.seenReasons.includes("composer_busy"), `expected composer_busy (ancestor), got ${JSON.stringify(busyAncestor.seenReasons)}`);
    assert.equal(busyAncestor.value.responseText, "Busy Ancestor Cleared OK");
    assert.equal(await session.evalJson<boolean>("Boolean(window.__sendWhileBusyAncestor)"), false);

    // 4. Obscured composer waits until overlay clears AFTER hydration; permanent overlay reports composer_obscured without clicking Send.
    const obscuredCleared = await observeReadiness((logs) =>
      runFollowUp(
        "t3-fu-obscured-clear",
        `<main>
          <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
          <div id="turns"></div>
          <div id="cover" style="position:fixed;inset:0;background:rgba(0,0,0,0.4);z-index:99"></div>
          <form>
            <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
            <button data-testid="send-button" disabled onclick="
              window.__sendWhileCovered = Boolean(document.querySelector('#cover'));
              const div = document.createElement('div');
              div.setAttribute('data-turn-key', 'a2');
              div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Obscured Cleared OK</div><button aria-label=\\'Copy\\'></button>';
              document.querySelector('#turns').appendChild(div);
            ">Send</button>
          </form>
          <script>
            document.querySelector('#prompt-textarea').addEventListener('input', () => {
              document.querySelector('[data-testid="send-button"]').disabled = false;
            });
            setTimeout(() => {
              document.querySelector('#loader').remove();
              document.querySelector('#turns').innerHTML =
                '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
            }, 450);
            setTimeout(() => { document.querySelector('#cover').remove(); }, 2300);
          </script>
        </main>`,
        8_000,
        async (line) => { logs.push(line); },
      ),
    );
    assert.ok(obscuredCleared.logs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)));
    assert.ok(obscuredCleared.seenReasons.includes("composer_obscured"), `expected composer_obscured, got ${JSON.stringify(obscuredCleared.seenReasons)}`);
    assert.equal(obscuredCleared.value.responseText, "Obscured Cleared OK");
    assert.equal(await session.evalJson<boolean>("Boolean(window.__sendWhileCovered)"), false);

    const permObs = await observeReadiness(async () => {
      await assert.rejects(
        runFollowUp(
          "t3-fu-obscured-perm",
          `<main>
            <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
            <div id="turns"></div>
            <div style="position:fixed;inset:0;background:rgba(0,0,0,0.4);z-index:99"></div>
            <form>
              <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
              <button data-testid="send-button" disabled onclick="window.__permObsClicks=(window.__permObsClicks||0)+1">Send</button>
            </form>
            <script>
              document.querySelector('#prompt-textarea').addEventListener('input', () => {
                document.querySelector('[data-testid="send-button"]').disabled = false;
              });
              setTimeout(() => {
                document.querySelector('#loader').remove();
                document.querySelector('#turns').innerHTML =
                  '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
              }, 450);
            </script>
          </main>`,
          3_500,
        ),
        /follow-up composer|aborted|Timed out/i,
      );
    });
    assert.ok(permObs.seenReasons.includes("composer_obscured"), `expected composer_obscured, got ${JSON.stringify(permObs.seenReasons)}`);
    assert.equal(await session.evalJson<number>("window.__permObsClicks || 0"), 0);

    // 5. Off-viewport composer scrolls into view once, re-reads geometry, and verifies obstruction.
    const offViewport = await runFollowUp(
      "t3-fu-offviewport",
      `<main>
        <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
        <div id="turns"></div>
        <div style="height:2600px"></div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a2');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Off Viewport OK</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#turns').appendChild(div);
          ">Send</button>
        </form>
        <script>
          const el = document.querySelector('#prompt-textarea');
          const origScroll = el.scrollIntoView.bind(el);
          window.__scrollCalls = 0;
          el.scrollIntoView = function(...args) {
            window.__scrollCalls += 1;
            return origScroll(...args);
          };
          el.addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
          setTimeout(() => {
            document.querySelector('#loader').remove();
            document.querySelector('#turns').innerHTML =
              '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
          }, 450);
        </script>
      </main>`,
    );
    assert.equal(offViewport.responseText, "Off Viewport OK");
    assert.equal(await session.evalJson<number>("window.__scrollCalls || 0"), 1);

    const offObs = await observeReadiness(async () => {
      await assert.rejects(
        runFollowUp(
          "t3-fu-offviewport-obscured",
          `<main>
            <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
            <div id="turns"></div>
            <div style="height:2600px"></div>
            <div style="position:fixed;inset:0;background:rgba(0,0,0,0.4);z-index:99"></div>
            <form>
              <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
              <button data-testid="send-button" disabled onclick="window.__offObsClicks=(window.__offObsClicks||0)+1">Send</button>
            </form>
            <script>
              const el = document.querySelector('#prompt-textarea');
              const origScroll = el.scrollIntoView.bind(el);
              const origRect = el.getBoundingClientRect.bind(el);
              window.__offScrollCalls = 0;
              window.__offRectAfterScroll = 0;
              el.scrollIntoView = function(...args) {
                window.__offScrollCalls += 1;
                return origScroll(...args);
              };
              el.getBoundingClientRect = function(...args) {
                if (window.__offScrollCalls >= 1) {
                  window.__offRectAfterScroll += 1;
                }
                return origRect(...args);
              };
              el.addEventListener('input', () => {
                document.querySelector('[data-testid="send-button"]').disabled = false;
              });
              setTimeout(() => {
                document.querySelector('#loader').remove();
                document.querySelector('#turns').innerHTML =
                  '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
              }, 450);
            </script>
          </main>`,
          3_500,
        ),
        /follow-up composer|aborted|Timed out/i,
      );
    });
    assert.ok((await session.evalJson<number>("window.__offScrollCalls || 0")) >= 1, "expected scrollIntoView to be called");
    assert.ok((await session.evalJson<number>("window.__offRectAfterScroll || 0")) >= 1, "expected geometry re-read after scroll");
    assert.ok(offObs.seenReasons.includes("composer_obscured"), `expected composer_obscured, got ${JSON.stringify(offObs.seenReasons)}`);
    assert.equal(await session.evalJson<number>("window.__offObsClicks || 0"), 0);
  });
  await t.test("Task 3 composer readiness: direct alertdialog, challenge widgets, unrelated chrome exclusion, and benign alert", async () => {
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    const observeDirect = async <T>(fn: () => Promise<T>) => {
      let hydrationCalls = 0;
      let readinessCalls = 0;
      const origEvalJson = session.evalJson.bind(session);
      session.evalJson = async <R>(js: string, opts?: ExecOptions): Promise<R> => {
        if (js.includes("Loading ChatGPT conversation")) hydrationCalls += 1;
        if (js.includes("controls_not_ready")) readinessCalls += 1;
        return origEvalJson<R>(js, opts);
      };
      try {
        const value = await fn();
        return { value, hydrationCalls, readinessCalls };
      } finally {
        session.evalJson = origEvalJson;
      }
    };
    const runFresh = (id: string, bodyHtml: string) => {
      session.html = `
        <main>
          ${bodyHtml}
          <form style="margin-top:80px">
            <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
            <button data-testid="send-button" disabled onclick="
              window.__directClicks = (window.__directClicks || 0) + 1;
              const div = document.createElement('div');
              div.setAttribute('data-turn-key', 'a1');
              div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Direct Readiness Allowed</div><button aria-label=\\'Copy\\'></button>';
              document.querySelector('#reply').appendChild(div);
            ">Send</button>
          </form>
          <div id="reply"></div>
          <script>
            document.querySelector('#prompt-textarea').addEventListener('input', () => {
              document.querySelector('[data-testid="send-button"]').disabled = false;
            });
          </script>
        </main>`;
      return chatgptDriver.run({
        session,
        job: {
          id,
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
        },
        prompt: "Direct readiness check",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(3_500),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      });
    };
    const runFollowUp = (id: string, bodyHtml: string) => {
      session.html = `
        <main>
          ${bodyHtml}
          <div id="turns">
            <div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>
          </div>
          <form style="margin-top:80px">
            <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
            <button data-testid="send-button" disabled onclick="
              window.__adClicks = (window.__adClicks || 0) + 1;
              const div = document.createElement('div');
              div.setAttribute('data-turn-key', 'a2');
              div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Benign Alert Allowed</div><button aria-label=\\'Copy\\'></button>';
              document.querySelector('#turns').appendChild(div);
            ">Send</button>
          </form>
          <script>
            document.querySelector('#prompt-textarea').addEventListener('input', () => {
              document.querySelector('[data-testid="send-button"]').disabled = false;
            });
          </script>
        </main>`;
      return chatgptDriver.run({
        session,
        job: {
          id,
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          chatUrl: convUrl,
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
        },
        prompt: "Follow-up alert check",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(7_000),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      });
    };

    // Direct waitForComposerReady() tests (fresh job -> hydrationCalls === 0, readinessCalls >= 1).
    const directCases: Array<{ name: string; html: string; expected: RegExp }> = [
      {
        name: "direct auth alertdialog",
        html: '<div role="alertdialog" style="position:fixed;top:0;right:0;padding:8px">Session expired. Please sign in to continue.</div>',
        expected: /ChatGPT dialog blocked submission: Session expired/,
      },
      {
        name: "direct rate-limit alertdialog",
        html: '<div role="alertdialog" style="position:fixed;top:0;right:0;padding:8px">Rate limit exceeded. Too many requests.</div>',
        expected: /ChatGPT rate limit blocked submission: Rate limit exceeded/,
      },
      {
        name: "direct challenge widget",
        html: '<div id="cf-challenge-running" style="padding:8px">Checking your browser</div>',
        expected: /ChatGPT challenge blocked submission/,
      },
      {
        name: "direct whitespace-only turnstile widget",
        html: '<div class="cf-turnstile" style="width:200px;height:60px">   </div>',
        expected: /ChatGPT challenge blocked submission: challenge interstitial/,
      },
      {
        name: "direct whitespace-only cloudflare challenge iframe",
        html: '<iframe srcdoc="" src="about:blank#challenges.cloudflare.com" style="width:300px;height:65px">\n  </iframe>',
        expected: /ChatGPT challenge blocked submission: challenge interstitial/,
      },
    ];
    for (const [idx, c] of directCases.entries()) {
      const obs = await observeDirect(async () => {
        await assert.rejects(runFresh(`t3-direct-${idx}`, c.html), c.expected, c.name);
      });
      assert.equal(obs.hydrationCalls, 0, `${c.name}: must bypass hydration`);
      assert.ok(obs.readinessCalls >= 1, `${c.name}: must execute waitForComposerReady`);
      assert.equal(await session.evalJson<number>("window.__directClicks || 0"), 0, c.name);
    }

    // Unrelated chrome exclusion for [role="alertdialog"] in BOTH direct readiness and follow-up.
    const unrelatedFresh = await observeDirect(() =>
      runFresh(
        "t3-direct-unrelated-ad",
        '<nav><div role="alertdialog" style="padding:8px">Session expired. Please sign in to continue.</div></nav>',
      ),
    );
    assert.equal(unrelatedFresh.hydrationCalls, 0);
    assert.ok(unrelatedFresh.readinessCalls >= 1);
    assert.equal(unrelatedFresh.value.responseText, "Direct Readiness Allowed");

    const unrelatedFollowUp = await observeDirect(() =>
      runFollowUp(
        "t3-fu-unrelated-ad",
        '<aside data-testid="sidebar"><div role="alertdialog" style="padding:8px">Session expired. Please sign in to continue.</div></aside>',
      ),
    );
    assert.ok(unrelatedFollowUp.hydrationCalls >= 1);
    assert.ok(unrelatedFollowUp.readinessCalls >= 1);
    assert.equal(unrelatedFollowUp.value.responseText, "Benign Alert Allowed");

    const benign = await runFollowUp("t3-fu-benign-alert", '<div role="alert">Info: draft saved</div>');
    assert.equal(benign.responseText, "Benign Alert Allowed");
  });
  await t.test("Task 3 auth hasComposer alignment: alternate selectors without model button", async () => {
    const cases: Array<{ name: string; composerHtml: string; selector: string }> = [
      {
        name: "Chat with ChatGPT aria-label",
        composerHtml: `<form><div aria-label="Chat with ChatGPT" contenteditable="true" role="textbox" style="height:40px"></div><button data-testid="send-button" disabled>Send</button></form>`,
        selector: '[aria-label="Chat with ChatGPT"]',
      },
      {
        name: "formless contenteditable textbox",
        composerHtml: `<div data-composer><div contenteditable="true" role="textbox" style="height:40px"></div><button data-testid="send-button" disabled>Send</button></div>`,
        selector: '[contenteditable="true"][role="textbox"]',
      },
    ];
    session.bypassAuthReadiness = false;
    for (const [idx, c] of cases.entries()) {
      session.html = `
        <main>
          ${c.composerHtml}
          <div id="reply"></div>
          <script>
            document.querySelector(${JSON.stringify(c.selector)}).addEventListener('input', () => {
              document.querySelector('[data-testid="send-button"]').disabled = false;
            });
            document.querySelector('[data-testid="send-button"]').addEventListener('click', () => {
              document.querySelector('#reply').innerHTML =
                '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Alternate Selector OK</div><button aria-label="Copy"></button></div>';
            });
          </script>
        </main>`;
      const result = await chatgptDriver.run({
        session,
        job: {
          id: `t3-alt-composer-${idx}`,
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
        },
        prompt: "Alternate selector test",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(4_500),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      });
      assert.equal(result.responseText, "Alternate Selector OK", c.name);
    }
  });
  await t.test("Task 3 conversation URL validation: root URL never persisted or treated as follow-up, valid follow-up URL preserved", async () => {
    const freshHtml = `
      <main>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a1');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Fresh Reply</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#reply').appendChild(div);
          ">Send</button>
        </form>
        <div id="reply"></div>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
        </script>
      </main>`;

    // 1. Fresh job with https://chatgpt.com/ snapshot URL must not persist root URL.
    const origEvalJson = session.evalJson.bind(session);
    session.html = freshHtml;
    session.evalJson = async <T>(js: string, opts?: ExecOptions): Promise<T> => {
      const res = await origEvalJson<T>(js, opts);
      if (js.includes("latestArtifactCount") && res && typeof res === "object") {
        return { ...(res as Record<string, unknown>), url: "https://chatgpt.com/" } as T;
      }
      return res;
    };
    try {
      const rootFinal = await chatgptDriver.run({
        session,
        job: {
          id: "t3-url-root-final",
          provider: "chatgpt",
          status: "running",
          phase: "awaiting_response",
          tier: "instant",
          cwd: root,
          promptPath: join(root, "prompt"),
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          responsePath: join(root, "response"),
          workerLogPath: join(root, "log"),
          artifactsDir: join(root, "artifacts"),
          artifacts: [],
          artifactsCapture: false,
          browserConfig: DEFAULT_ORACLE_CONFIG.browser,
          workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
        },
        prompt: "Fresh root final URL",
        artifactsDir: join(root, "artifacts"),
        signal: AbortSignal.timeout(5_000),
        log: async () => {},
        onPhase: async () => {},
        onArchiveUploaded: async () => {},
        onConversation: async () => {},
      });
      assert.equal(rootFinal.responseText, "Fresh Reply");
      assert.equal(rootFinal.chatUrl, undefined);
      assert.equal(rootFinal.conversationId, undefined);
    } finally {
      session.evalJson = origEvalJson;
    }

    // 2. Non-empty invalid follow-up URLs must fail closed before navigation, eval, or Send.
    for (const [label, badUrl] of [
      ["root", "https://chatgpt.com/"],
      ["non-conversation", "https://chatgpt.com/g/not-a-conversation"],
      ["wrong-host", "https://chatgpt.com.evil.example/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60"],
    ] as const) {
      let openCalls = 0;
      let evalCalls = 0;
      let clickCalls = 0;
      let archiveDeleted = false;
      const origOpen = session.open.bind(session);
      const origEvalJson = session.evalJson.bind(session);
      const origEvalRaw = session.evalRaw.bind(session);
      const origClick = session.click.bind(session);
      session.open = async (url, opts) => {
        openCalls += 1;
        return origOpen(url, opts);
      };
      session.evalJson = async <T>(js: string, opts?: ExecOptions): Promise<T> => {
        evalCalls += 1;
        return origEvalJson<T>(js, opts);
      };
      session.evalRaw = async (js, opts) => {
        evalCalls += 1;
        return origEvalRaw(js, opts);
      };
      session.click = async (selector, opts) => {
        clickCalls += 1;
        return origClick(selector, opts);
      };
      try {
        await assert.rejects(
          chatgptDriver.run({
            session,
            job: {
              id: `t3-url-invalid-${label}`,
              provider: "chatgpt",
              status: "running",
              phase: "awaiting_response",
              tier: "instant",
              chatUrl: badUrl,
              cwd: root,
              promptPath: join(root, "prompt"),
              createdAt: new Date().toISOString(),
              updatedAt: new Date().toISOString(),
              responsePath: join(root, "response"),
              workerLogPath: join(root, "log"),
              artifactsDir: join(root, "artifacts"),
              artifacts: [],
              artifactsCapture: false,
              browserConfig: DEFAULT_ORACLE_CONFIG.browser,
              workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
            },
            prompt: `Invalid URL input (${label})`,
            artifactsDir: join(root, "artifacts"),
            signal: AbortSignal.timeout(4_000),
            log: async () => {},
            onPhase: async () => {},
            onArchiveUploaded: async () => { archiveDeleted = true; },
            onConversation: async () => {},
          }),
          /Invalid ChatGPT follow-up conversation URL/i,
          label,
        );
        assert.equal(openCalls, 0, `${label}: must not navigate`);
        assert.equal(evalCalls, 0, `${label}: must not evaluate page JS`);
        assert.equal(clickCalls, 0, `${label}: must not click Send`);
        assert.equal(archiveDeleted, false, `${label}: must not delete archive`);
      } finally {
        session.open = origOpen;
        session.evalJson = origEvalJson;
        session.evalRaw = origEvalRaw;
        session.click = origClick;
      }
    }

    // 2b. Whitespace-only job.chatUrl retains fresh-job behavior.
    session.html = freshHtml;
    const emptyChatUrl = await chatgptDriver.run({
      session,
      job: {
        id: "t3-url-whitespace-input",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        chatUrl: "   ",
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
      },
      prompt: "Whitespace chatUrl input",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(4_000),
      log: async () => {},
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    assert.equal(emptyChatUrl.responseText, "Fresh Reply");
    assert.equal(emptyChatUrl.chatUrl, undefined);
    assert.equal(emptyChatUrl.conversationId, undefined);

    // 3. Follow-up job preserves valid conversation URL even if finalSnap.url lacks /c/<id>.
    const convUrl = "https://chatgpt.com/c/6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    const convId = "6b2c0bd9-7580-83e8-95fc-bcb0b372bd60";
    session.html = `
      <main>
        <div id="loader" aria-label="Loading ChatGPT conversation" style="height:20px">Loading...</div>
        <div id="turns"></div>
        <form>
          <div id="prompt-textarea" contenteditable="true" role="textbox" style="height:40px"></div>
          <button data-testid="send-button" disabled onclick="
            const div = document.createElement('div');
            div.setAttribute('data-turn-key', 'a2');
            div.innerHTML = '<h4>ChatGPT said:</h4><div class=\\'markdown\\'>Preserved URL Reply</div><button aria-label=\\'Copy\\'></button>';
            document.querySelector('#turns').appendChild(div);
          ">Send</button>
        </form>
        <script>
          document.querySelector('#prompt-textarea').addEventListener('input', () => {
            document.querySelector('[data-testid="send-button"]').disabled = false;
          });
          setTimeout(() => {
            document.querySelector('#loader').remove();
            document.querySelector('#turns').innerHTML =
              '<div data-turn-key="a1"><h4>ChatGPT said:</h4><div class="markdown">Earlier</div><button aria-label="Copy"></button></div>';
          }, 450);
        </script>
      </main>`;
    const logs: string[] = [];
    const preserved = await chatgptDriver.run({
      session,
      job: {
        id: "t3-url-preserve",
        provider: "chatgpt",
        status: "running",
        phase: "awaiting_response",
        tier: "instant",
        chatUrl: convUrl,
        cwd: root,
        promptPath: join(root, "prompt"),
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        responsePath: join(root, "response"),
        workerLogPath: join(root, "log"),
        artifactsDir: join(root, "artifacts"),
        artifacts: [],
        artifactsCapture: false,
        browserConfig: DEFAULT_ORACLE_CONFIG.browser,
        workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 30, completionTimeoutMs: 2_500 },
      },
      prompt: "Preserve follow-up URL",
      artifactsDir: join(root, "artifacts"),
      signal: AbortSignal.timeout(6_000),
      log: async (line) => { logs.push(line); },
      onPhase: async () => {},
      onArchiveUploaded: async () => {},
      onConversation: async () => {},
    });
    assert.ok(logs.some((l) => /Waiting for ChatGPT conversation hydration/.test(l)), "expected Path 1 to observe loading indicator");
    assert.equal(preserved.responseText, "Preserved URL Reply");
    assert.equal(preserved.chatUrl, convUrl);
    assert.equal(preserved.conversationId, convId);
  });
  await t.test("Grok reads all markdown blocks once", async () => {
    const result = await run(
      "grok",
      `
      <button aria-label="Model: Auto">Auto</button><textarea aria-label="Message Grok"></textarea>
      <button aria-label="Submit" onclick="document.body.append(document.querySelector('#turn').content.cloneNode(true))">Send</button>
      <template id="turn"><div id="response-1"><div data-testid="assistant-message" class="prose"><span>Grok</span>${markdown}</div>
        <button aria-label="Copy response"></button></div></template>
    `,
    );
    assert.equal(result.responseText, "First block\n\nSecond block");
  });
});

test("ChatGPT and Grok drivers preserve completed response with warnings when artifact capture throws", async (t) => {
  const prevBin = process.env.PI_ORACLE_AGENT_BROWSER_BIN;
  process.env.PI_ORACLE_AGENT_BROWSER_BIN = "/usr/bin/true";
  resetAgentBrowserCommandCache();
  t.after(() => {
    if (prevBin === undefined) delete process.env.PI_ORACLE_AGENT_BROWSER_BIN;
    else process.env.PI_ORACLE_AGENT_BROWSER_BIN = prevBin;
    resetAgentBrowserCommandCache();
  });

  const baseJob = (provider: "chatgpt" | "grok", chatUrl: string): OracleJob => ({
    id: "job-artifact-fallback",
    provider,
    tier: provider === "chatgpt" ? "instant" : undefined,
    mode: provider === "grok" ? "auto" : undefined,
    status: "running",
    phase: "awaiting_response",
    cwd: "/tmp",
    promptPath: "/tmp/prompt.md",
    chatUrl,
    artifactsCapture: true,
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    responsePath: "/tmp/response.md",
    workerLogPath: "/tmp/worker.log",
    artifactsDir: "/tmp/artifacts",
    artifacts: [],
    workerConfig: { ...DEFAULT_ORACLE_CONFIG.worker, pollMs: 10 },
    browserConfig: DEFAULT_ORACLE_CONFIG.browser,
  });

  let chatGptSent = false;
  let chatGptHydrationPolls = 0;
  const chatGptSession = {
    sessionName: "test-chatgpt",
    open: async () => undefined,
    click: async (selector: string) => {
      if (selector.includes("send-button") || selector.includes("data-oracle-send-target")) chatGptSent = true;
    },
    press: async () => undefined,
    evalRaw: async () => "",
    getUrl: async () => "https://chatgpt.com/c/conv-1",
    run: async () => ({ stdout: "", stderr: "", code: 0 }),
    evalJson: async (js: string) => {
      if (js.includes("waiting_for_session")) return { authenticated: true, accountHint: "test@example.com" };
      if (js.includes("hasModelButton")) {
        return { bodyText: "Ask anything", hasComposer: true, hasModelButton: true, noticeTexts: [] };
      }
      if (js.includes("Loading ChatGPT conversation")) {
        chatGptHydrationPolls += 1;
        return { loading: chatGptHydrationPolls === 1, hasTurns: true };
      }
      if (js.includes("controls_not_ready")) {
        return { ready: true, reason: "ok", visibleDialogTexts: [] };
      }
      if (js.includes('role="slider"')) return { found: true, min: 0, max: 4, now: 0, announcement: "Instant, 1 of 5" };
      if (js.includes("composer_text_mismatch")) {
        return {
          ok: true,
          diagnostics: {
            url: "https://chatgpt.com/c/conv-1",
            hasOwningForm: true,
            sendScope: "owning_form",
            matchedButton: null,
          },
        };
      }
      if (js.includes("data-oracle-send-target")) {
        return {
          found: true,
          textStillPresent: true,
          diagnostics: {
            url: "https://chatgpt.com/c/conv-1",
            hasOwningForm: true,
            sendScope: "owning_form",
            matchedButton: { tag: "BUTTON", testid: "send-button", ariaLabel: null },
          },
        };
      }
      if (js.includes("send-button")) return { selector: 'button[data-testid="send-button"]' };
      if (js.includes("latestArtifactCount")) {
        return {
          url: "https://chatgpt.com/c/conv-1",
          isGenerating: false,
          headingCount: chatGptSent ? 1 : 0,
          copyCount: chatGptSent ? 1 : 0,
          hasTurnKeyIdentity: false,
          hasNewTurn: chatGptSent,
          latestHasCopy: chatGptSent,
          latestText: chatGptSent ? "Completed ChatGPT answer" : "",
          latestArtifactCount: 0,
        };
      }
      if (js.includes("headingCount")) {
        return { headingCount: 0, copyCount: 0, alertCount: 0, dialogCount: 0, isGenerating: false, lastTurnKey: "" };
      }
      if (js.includes("a[download]") || js.includes("candidate")) throw new Error("Execution context was destroyed");
      return { ok: true };
    },
  } as unknown as BrowserSession;

  const chatResult = await chatgptDriver.run({
    job: baseJob("chatgpt", "https://chatgpt.com/c/conv-1"),
    prompt: "Give a concise answer",
    session: chatGptSession,
    artifactsDir: "/tmp/artifacts",
    signal: new AbortController().signal,
    log: async () => undefined,
    onPhase: async () => undefined,
    onArchiveUploaded: async () => undefined,
    onConversation: async () => undefined,
  });
  assert.equal(chatResult.responseText, "Completed ChatGPT answer");
  assert.deepEqual(chatResult.artifacts, []);
  assert.ok(chatResult.artifactWarnings?.some((w) => /Execution context was destroyed/.test(w)));

  let grokSent = false;
  const grokSession = {
    sessionName: "test-grok",
    open: async () => undefined,
    click: async (selector: string) => {
      if (selector.includes("Submit")) grokSent = true;
    },
    press: async () => undefined,
    evalRaw: async () => "",
    getUrl: async () => "https://grok.com/c/grok-1",
    run: async () => ({ stdout: "", stderr: "", code: 0 }),
    evalJson: async (js: string) => {
      if (js.includes("waiting_for_session")) return { authenticated: true, accountHint: "Account menu" };
      if (js.includes("hasModelButton")) return { bodyText: "Ask anything", hasComposer: true, hasModelButton: true };
      if (js.includes('button[aria-label^="Model:"]')) return { label: "Model: Auto" };
      if (js.includes('aria-label="Submit"')) return { selector: 'button[aria-label="Submit"]' };
      if (js.includes("latestCopyReady")) {
        return {
          url: "https://grok.com/c/grok-1",
          isGenerating: false,
          responseCount: grokSent ? 1 : 0,
          latestCopyReady: grokSent,
          latestText: grokSent ? "Completed Grok answer" : "",
          latestArtifactCount: 0,
        };
      }
      if (js.includes("responseCount")) return { responseCount: 0, alertCount: 0 };
      if (js.includes("a[download]") || js.includes("candidate")) throw new Error("Target page closed");
      return { ok: true };
    },
  } as unknown as BrowserSession;

  const grokResult = await grokDriver.run({
    job: baseJob("grok", "https://grok.com/c/grok-1"),
    prompt: "Give a concise answer",
    session: grokSession,
    artifactsDir: "/tmp/artifacts",
    signal: new AbortController().signal,
    log: async () => undefined,
    onPhase: async () => undefined,
    onArchiveUploaded: async () => undefined,
    onConversation: async () => undefined,
  });
  assert.equal(grokResult.responseText, "Completed Grok answer");
  assert.deepEqual(grokResult.artifacts, []);
  assert.ok(grokResult.artifactWarnings?.some((w) => /Target page closed/.test(w)));
});
