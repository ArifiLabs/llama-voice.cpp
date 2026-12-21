#pragma once

#include <string>

namespace llama_voice {

// Zero-dependency single-file Web Voice Console embedded into llama-voice-server (GET /).
// Split into <14 KB string chunks to remain strictly compliant with MSVC C2026 limits.
inline const std::string & embedded_web_ui_html() {
    static const std::string html = []() {
        std::string s;
        s.reserve(48000);
        s += R"LVUI(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>llama-voice.cpp: Local Voice Console</title>
<style>
:root{--bg:#07070a;--card:#111218;--card2:#171822;--bdr:#242636;--txt:#eceef4;--mut:#8f95ab;--acc:#ff7a00;--acc2:#ff9a3c;--ok:#7cd97c;--warn:#f5b942;--err:#f26464;--mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;--sans:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font-family:var(--sans);font-size:14px;line-height:1.45;min-height:100vh}
header{position:sticky;top:0;z-index:10;background:rgba(7,7,10,.9);backdrop-filter:blur(10px);border-bottom:1px solid var(--bdr);padding:12px 20px;display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:16px;letter-spacing:-.02em}
.dot{width:10px;height:10px;border-radius:50%;background:var(--ok);box-shadow:0 0 10px var(--ok)}
.dot.sleep{background:var(--warn);box-shadow:0 0 10px var(--warn)}
.brand span.ver{font-family:var(--mono);font-size:11px;color:var(--acc);background:rgba(255,122,0,.12);border:1px solid rgba(255,122,0,.35);padding:2px 7px;border-radius:99px}
.pills{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.pill{font-family:var(--mono);font-size:11px;color:var(--mut);background:var(--card);border:1px solid var(--bdr);padding:4px 9px;border-radius:99px}
.pill b{color:var(--txt);font-weight:600}
.pill.ok{border-color:rgba(124,217,124,.35);color:var(--ok)}
.pill.acc{border-color:rgba(255,122,0,.4);color:var(--acc2)}
main{max-width:1180px;margin:0 auto;padding:18px 20px 48px}
nav.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:18px;border-bottom:1px solid var(--bdr);padding-bottom:12px}
.tab{background:var(--card);color:var(--mut);border:1px solid var(--bdr);padding:9px 15px;border-radius:10px;cursor:pointer;font-weight:600;font-size:13px;transition:.15s}
.tab:hover{color:var(--txt);border-color:#3a3d54}
.tab.active{background:rgba(255,122,0,.14);color:var(--acc2);border-color:var(--acc)}
section.pane{display:none}
section.pane.active{display:block}
.grid2{display:grid;grid-template-columns:1.35fr 1fr;gap:16px}
@media(max-width:860px){.grid2{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--bdr);border-radius:14px;padding:18px}
.card h2{margin:0 0 6px;font-size:16px;letter-spacing:-.01em}
.sub{color:var(--mut);font-size:12.5px;margin:0 0 14px}
label{display:block;font-size:12px;color:var(--mut);margin:10px 0 4px}
input[type=text],input[type=number],select,textarea{width:100%;background:var(--bg);color:var(--txt);border:1px solid var(--bdr);border-radius:9px;padding:9px 11px;font-family:inherit;font-size:13.5px;outline:none}
input:focus,select:focus,textarea:focus{border-color:var(--acc)}
textarea{min-height:92px;resize:vertical}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.row>*{flex:1}
.row>.fit{flex:0 0 auto}
button.btn{background:var(--acc);color:#09090b;border:none;padding:9px 16px;border-radius:9px;font-weight:700;font-size:13px;cursor:pointer;transition:.15s}
button.btn:hover{background:var(--acc2)}
button.btn:disabled{opacity:.45;cursor:not-allowed}
button.sec{background:var(--card2);color:var(--txt);border:1px solid var(--bdr);padding:8px 13px;border-radius:9px;font-weight:600;font-size:12.5px;cursor:pointer}
button.sec:hover{border-color:#444862}
button.danger{background:rgba(242,100,100,.14);color:var(--err);border:1px solid rgba(242,100,100,.35);padding:6px 10px;border-radius:8px;font-size:12px;font-weight:600;cursor:pointer}
.steps{display:flex;gap:6px;margin:14px 0}
.st{flex:1;height:6px;border-radius:99px;background:var(--bdr);transition:.25s}
.st.done{background:var(--ok)}
.st.cur{background:var(--acc)}
.prompt-box{background:var(--bg);border:1px solid var(--bdr);border-radius:12px;padding:16px;margin:12px 0;text-align:center}
.prompt-meta{font-family:var(--mono);font-size:11px;color:var(--acc2);text-transform:uppercase;letter-spacing:.05em}
.prompt-style{font-size:12px;color:var(--mut);margin:4px 0 10px}
.prompt-text{font-size:19px;font-weight:600;color:#fff;line-height:1.35;margin:6px 0}
.mic-wrap{display:flex;flex-direction:column;align-items:center;gap:10px;margin:16px 0}
.mic-ring{width:96px;height:96px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:radial-gradient(circle,rgba(255,122,0,.18),transparent 70%);border:2px solid var(--bdr);transition:.12s}
.mic-ring.rec{border-color:var(--acc);box-shadow:0 0 28px rgba(255,122,0,.45)}
.mic-btn{width:68px;height:68px;border-radius:50%;border:none;background:var(--acc);color:#09090b;font-weight:800;font-size:12px;cursor:pointer;display:flex;align-items:center;justify-content:center}
.mic-btn.rec{background:var(--err);color:#fff}
.meter{width:100%;max-width:340px;height:8px;border-radius:99px;background:var(--bg);border:1px solid var(--bdr);overflow:hidden}
.meter-fill{height:100%;width:0%;background:linear-gradient(90deg,var(--ok),var(--acc),var(--err));transition:width .06s}
.fb{border-radius:10px;padding:11px 13px;font-size:12.5px;margin-top:10px;border:1px solid var(--bdr);background:var(--card2);display:none}
.fb.show{display:block}
.fb.ok{border-color:rgba(124,217,124,.45);background:rgba(124,217,124,.09);color:#d7f7d7}
.fb.warn{border-color:rgba(245,185,66,.45);background:rgba(245,185,66,.09);color:#fce3aa}
.fb.err{border-color:rgba(242,100,100,.45);background:rgba(242,100,100,.09);color:#ffd2d2}
.spk-list{display:flex;flex-direction:column;gap:10px;margin-top:10px}
.spk-item{background:var(--bg);border:1px solid var(--bdr);border-radius:11px;padding:12px;display:flex;align-items:center;justify-content:space-between;gap:10px}
.spk-name{font-weight:700;font-size:14px}
.spk-meta{font-family:var(--mono);font-size:11.5px;color:var(--mut)}
.chat-log{background:var(--bg);border:1px solid var(--bdr);border-radius:12px;padding:14px;height:330px;overflow-y:auto;display:flex;flex-direction:column;gap:10px;margin-bottom:12px}
.msg{max-width:84%;padding:10px 13px;border-radius:12px;font-size:13.5px}
.msg.user{align-self:flex-end;background:rgba(255,122,0,.15);border:1px solid rgba(255,122,0,.35)}
.msg.asst{align-self:flex-start;background:var(--card2);border:1px solid var(--bdr)}
.msg.sys{align-self:center;font-family:var(--mono);font-size:11px;color:var(--mut);background:transparent;padding:2px 6px}
.stt-conf{color:var(--txt)}
.stt-tent{color:#f5b942;border-bottom:1.5px dashed rgba(245,185,66,.78);padding-bottom:1px}
.stt-tent.rev{background:rgba(245,185,66,.18);border-radius:4px;padding:0 3px}
.stt-rev-pill{display:inline-block;margin-left:7px;font-family:var(--mono);font-size:10px;color:#fce3aa;background:rgba(245,185,66,.16);border:1px solid rgba(245,185,66,.4);border-radius:99px;padding:1px 6px;vertical-align:middle}
.badge{display:inline-block;font-family:var(--mono);font-size:10.5px;padding:2px 7px;border-radius:99px;background:rgba(124,217,124,.15);color:var(--ok);border:1px solid rgba(124,217,124,.35);margin-right:6px}
.mono-out{background:var(--bg);border:1px solid var(--bdr);border-radius:10px;padding:12px;font-family:var(--mono);font-size:12px;white-space:pre-wrap;min-height:120px;max-height:360px;overflow:auto}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.chip{background:var(--bg);color:var(--mut);border:1px solid var(--bdr);border-radius:99px;padding:4px 10px;font-size:11.5px;cursor:pointer}
.chip.on{color:var(--acc2);border-color:var(--acc);background:rgba(255,122,0,.12)}
audio{width:100%;margin-top:10px}
.note{font-size:11.5px;color:var(--mut);margin-top:10px}
.ld-strip{display:flex;flex-wrap:wrap;gap:8px 10px;align-items:center}
.ld-strip select{width:auto;padding:7px 9px;font-size:12.5px}
.ld-chk{display:inline-flex;align-items:center;gap:6px;margin:0;font-size:12.5px;color:var(--txt);cursor:pointer}
.ld-chk input{accent-color:var(--acc)}
.ld-sep{width:1px;height:22px;background:var(--bdr)}
.ld-strip button.ld-stop{background:var(--err);color:#fff}
.pill.ld-err{border-color:rgba(242,100,100,.45);color:var(--err)}
.ld-stat{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px;align-items:center}
.ld-feed{height:340px;overflow-y:auto;background:var(--bg);border:1px solid var(--bdr);border-radius:12px;padding:10px;display:flex;flex-direction:column;gap:8px}
.ld-empty{margin:auto;color:var(--mut);font-size:12.5px;text-align:center;max-width:430px}
.ld-card{--c:#ffb020;background:var(--card);border:1px solid var(--bdr);border-left:4px solid var(--c);border-radius:10px;padding:9px 12px;animation:ldIn .22s ease-out;transition:opacity .15s}
@keyframes ldIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.ld-top{display:flex;flex-wrap:wrap;align-items:center;gap:7px;margin-bottom:4px}
.ld-badge{display:inline-flex;align-items:center;gap:6px;font-weight:700;font-size:13px;color:var(--c)}
.ld-badge i{width:8px;height:8px;border-radius:50%;background:var(--c);display:inline-block}
.ld-guest,.ld-ov{font-family:var(--mono);font-size:10px;padding:1px 7px;border-radius:99px;border:1px solid}
.ld-guest{color:var(--warn);border-color:rgba(245,185,66,.45);background:rgba(245,185,66,.1)}
.ld-ov{color:var(--err);border-color:rgba(242,100,100,.45);background:rgba(242,100,100,.1)}
.ld-ren{background:transparent;border:1px solid var(--bdr);color:var(--mut);border-radius:7px;font-size:11px;padding:2px 8px;cursor:pointer}
.ld-ren:hover{color:var(--txt);border-color:var(--c)}
.ld-time{margin-left:auto;font-family:var(--mono);font-size:11px;color:var(--mut)}
.ld-txt{font-size:14.5px;line-height:1.5;color:var(--txt);white-space:pre-wrap;word-break:break-word}
.ld-card.live .ld-txt{color:#c9cde0}
.ld-card.live .ld-txt::after{content:"\2588";color:var(--c);margin-left:2px;animation:ldBl 1s steps(2) infinite}
@keyframes ldBl{50%{opacity:0}}
.ld-card [hidden]{display:none!important}
.ld-feed.hl .ld-card{opacity:.32}
.ld-feed.hl .ld-card.hl{opacity:1;box-shadow:0 0 0 1px var(--c)}
.ld-tl{display:block;width:100%;border-radius:10px;border:1px solid var(--bdr);cursor:pointer}
.ld-bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:14px}
</style>
</head>
)LVUI";

        s += R"LVUI(<body>
<header>
  <div class="brand">
    <div id="hDot" class="dot"></div>
    <span>llama-voice.cpp</span>
    <span class="ver">v0.7.3</span>
  </div>
  <div class="pills" id="healthPills">
    <span class="pill">Connecting...</span>
  </div>
</header>

<main>
  <nav class="tabs">
    <button class="tab active" data-tab="enroll">Voice ID Training</button>
    <button class="tab" data-tab="live">Live Voice Chat</button>
    <button class="tab" data-tab="tts">TTS Studio</button>
    <button class="tab" data-tab="stt">Transcribe &amp; Diarize</button>
    <button class="tab" data-tab="diar">Live Diarize</button>
    <button class="tab" data-tab="duplex">Duplex Talk</button>
    <button class="tab" data-tab="lab">Denoise &amp; Echo Lab</button>
  </nav>

  <!-- TAB 1: GUIDED VOICE ENROLLMENT WIZARD -->
  <section id="tab-enroll" class="pane active">
    <div class="grid2">
      <div class="card">
        <h2>Guided Voice ID Enrollment</h2>
        <p class="sub">Train a personal voiceprint in 5 short guided prompts (~20 seconds) with Silero VAD quality gating, outlier rejection, and a live verification test.</p>

        <div class="row">
          <div>
            <label for="enrollName">Person's Name</label>
            <input id="enrollName" type="text" placeholder="e.g. Angelo, Sarah, Guest">
          </div>
          <div class="fit" style="padding-top:24px">
            <button class="sec" id="btnResetWizard">Restart Wizard</button>
          </div>
        </div>

        <div class="steps" id="stepBars">
          <div class="st cur"></div><div class="st"></div><div class="st"></div>
          <div class="st"></div><div class="st"></div><div class="st"></div>
        </div>

        <div class="prompt-box">
          <div class="prompt-meta" id="pMeta">STEP 1 OF 5</div>
          <div class="prompt-style" id="pStyle">Loading guided voice prompts...</div>
          <div class="prompt-text" id="pText">Enter a name above and press Record to speak the prompt.</div>
        </div>

        <div class="mic-wrap">
          <div class="mic-ring" id="enrollRing">
            <button class="mic-btn" id="btnEnrollRec">REC</button>
          </div>
          <div class="meter"><div class="meter-fill" id="enrollMeter"></div></div>
          <div class="row" style="justify-content:center;width:100%">
            <span id="enrollTimer" class="pill">Ready: click REC, speak, click STOP</span>
            <label class="sec fit" style="margin:0;cursor:pointer">
              Upload WAV
              <input id="enrollFile" type="file" accept="audio/*" style="display:none">
            </label>
          </div>
        </div>

        <div id="enrollFeedback" class="fb"></div>
      </div>

      <div class="card">
        <div class="row" style="justify-content:space-between">
          <h2 style="margin:0">Enrolled People</h2>
          <button class="sec fit" id="btnQuickVerify">Quick Voice Test</button>
        </div>
        <p class="sub">Automatically recognized during Live Voice Chat, HTTP transcription, and Home Assistant Wyoming ASR.</p>
        <div id="spkList" class="spk-list"><div class="note">Loading profiles...</div></div>
        <div id="verifyBox" class="fb"></div>
        <div id="guestSection" style="margin-top:12px;display:none">
          <div class="row" style="justify-content:space-between;margin-bottom:6px">
            <h3 style="margin:0;font-size:14px">Discovered Guests</h3>
            <span class="note">Unenrolled voices detected automatically</span>
          </div>
          <div id="guestList" class="spk-list"></div>
        </div>
        <div id="memPanel" style="margin-top:12px;display:none;border-top:1px solid var(--border);padding-top:10px">
          <div class="row" style="justify-content:space-between;margin-bottom:6px">
            <h3 id="memTitle" style="margin:0;font-size:14px">Speaker Memory</h3>
            <div class="row fit">
              <button class="sec fit" id="btnAddFact">+ Pin Fact</button>
              <button class="danger fit" id="btnClearMem">Clear</button>
              <button class="sec fit" id="btnCloseMem">Close</button>
            </div>
          </div>
          <div id="memBody" class="note"></div>
        </div>
        <p class="note">Privacy: zero raw audio is saved to disk. Only compact ~5 KB Wespeaker mathematical voiceprint embeddings and local ambiguity-gated memory JSON are stored when <code>--speaker-dir</code> is configured.</p>
      </div>
    </div>
  </section>

  <!-- TAB 2: LIVE REALTIME VOICE CHAT -->
  <section id="tab-live" class="pane">
    <div class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:10px">
        <div>
          <h2 style="margin:0">Full-Duplex Voice Chat (<code>/v1/realtime</code>)</h2>
          <p class="sub" style="margin:2px 0 0">Native neural Silero VAD v5 barge-in + speaker identification + streaming TTS playback.</p>
        </div>
        <div class="row fit">
          <button class="btn fit" id="btnWsToggle">Connect &amp; Start Mic</button>
          <button class="sec fit" id="btnWsCancel" disabled>Barge-In / Stop Audio</button>
        </div>
      </div>

      <div class="row" style="margin-bottom:12px">
        <div>
          <label>Assistant Voice</label>
          <select id="liveVoice"></select>
        </div>
        <div>
          <label>Turn Style (Barge-In)</label>
          <select id="liveTurnStyle">
            <option value="balanced" selected>Balanced (260 ms confirm)</option>
            <option value="patient">Patient (380 ms, cough/backchannel safe)</option>
            <option value="assertive">Assertive (180 ms rapid cut-in)</option>
          </select>
        </div>
        <div>
          <label>Silence Commit (ms)</label>
          <input id="liveSilence" type="number" value="650" min="250" max="2500" step="50">
        </div>
        <div>
          <label>VAD Sensitivity (0.1 to 0.9)</label>
          <input id="liveThresh" type="number" value="0.45" min="0.1" max="0.9" step="0.05">
        </div>
        <div class="fit" style="padding-top:22px">
          <label style="display:flex;align-items:center;gap:6px;margin:0;cursor:pointer">
            <input id="liveSmartEos" type="checkbox" checked> Smart-EOS
          </label>
        </div>
      </div>

      <div class="row" style="margin-bottom:10px;align-items:center">
        <div class="meter" style="max-width:220px"><div class="meter-fill" id="liveMeter"></div></div>
        <span id="turnDecisionPill" class="pill">TurnController: idle (0 MiB VRAM)</span>
        <span id="liveBridgePill" class="pill">LLM Bridge: checking...</span>
      </div>

      <div id="dualLanes" style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px">
        <div style="background:rgba(139,92,246,.08);border:1px solid rgba(139,92,246,.32);border-radius:8px;padding:7px 10px;min-height:46px">
          <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:600;color:#c4b5fd;margin-bottom:3px">
            <span>THINKING LANE</span>
            <span id="thinkLaneBadge" style="font-weight:500;opacity:.85">idle</span>
          </div>
          <div id="thinkLaneText" style="font-size:12px;color:var(--mut);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">Waiting for reasoning tokens...</div>
        </div>
        <div style="background:rgba(249,115,22,.08);border:1px solid rgba(249,115,22,.32);border-radius:8px;padding:7px 10px;min-height:46px">
          <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:600;color:#fdba74;margin-bottom:3px">
            <span>VOICE LANE</span>
            <span id="voiceLaneBadge" style="font-weight:500;opacity:.85">idle</span>
          </div>
          <div id="voiceLaneText" style="font-size:12px;color:var(--txt);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">Ready to speak...</div>
        </div>
      </div>

      <div id="chatLog" class="chat-log">
        <div class="msg sys">Click "Connect &amp; Start Mic" to open a live full-duplex session, or type a message below.</div>
      </div>

      <div class="row">
        <input id="liveText" type="text" placeholder="Type a prompt to speak/chat over WebSocket...">
        <button class="btn fit" id="btnLiveSend">Send</button>
      </div>
    </div>
  </section>

  <!-- TAB 3: TTS STUDIO -->
  <section id="tab-tts" class="pane">
    <div class="card">
      <h2>TTS Voice Studio</h2>
      <p class="sub">Test Reverb-TTS, OmniVoice, Breeze-TTS-2 (Voice Design, Clone, Dual-CFG, inline cues), Qwen3-TTS-12Hz, Kokoro-82M, and Kale-Nano directly on your local GPU/CPU.</p>

      <div class="chips" id="engChips">
        <span class="chip on" data-eng="all">All Engines</span>
        <span class="chip" data-eng="breeze-tts-2">Breeze-TTS-2</span>
        <span class="chip" data-eng="qwen3-tts-12hz">Qwen3-TTS-12Hz</span>
        <span class="chip" data-eng="reverb-tts">Reverb-TTS</span>
        <span class="chip" data-eng="kokoro-82m">Kokoro-82M</span>
        <span class="chip" data-eng="kale-nano">Kale-Nano</span>
      </div>

      <div class="row">
        <div>
          <label>Voice</label>
          <select id="ttsVoice"></select>
        </div>
        <div>
          <label>Format</label>
          <select id="ttsFmt">
            <option value="wav">WAV (16-bit PCM)</option>
            <option value="wav24">WAV (24-bit Studio)</option>
            <option value="wav32">WAV (32-bit Float)</option>
            <option value="flac">FLAC (Lossless)</option>
            <option value="opus">Opus (Ogg)</option>
          </select>
        </div>
        <div>
          <label>Speed (<span id="ttsSpeedVal">1.00</span>x)</label>
          <input id="ttsSpeed" type="range" min="0.7" max="1.4" step="0.05" value="1.0" style="width:100%">
        </div>
        <div>
          <label>Steps (<span id="ttsStepsVal">12</span>)</label>
          <input id="ttsSteps" type="range" min="8" max="32" step="1" value="12" style="width:100%">
        </div>
        <div style="max-width:100px">
          <label>Seed</label>
          <input id="ttsSeed" type="number" step="1" min="0" placeholder="auto">
        </div>
      </div>

      <div class="row">
        <div style="flex:2">
          <label>Voice Direction / Acting Instruction (Breeze-TTS-2, Qwen3-TTS, OmniVoice)</label>
          <input id="ttsInstruct" type="text" placeholder="Optional: e.g. Speak in a hushed whisper / Warm British wit">
        </div>
        <div>
          <label>Clone Persona Ref (optional)</label>
          <input id="ttsRefVoice" type="text" placeholder="e.g. jarvis, noir, hal9000, smith">
        </div>
        <div style="max-width:110px">
          <label>CFG Ref</label>
          <input id="ttsCfgRef" type="number" step="0.1" min="0" max="5" placeholder="2.3">
        </div>
        <div style="max-width:110px">
          <label>CFG Ins</label>
          <input id="ttsCfgIns" type="number" step="0.1" min="0" max="5" placeholder="1.5">
        </div>
      </div>

      <div class="row" style="margin-top:8px">
        <input id="vdPresetName" type="text" placeholder="Save current Voice Design preset (e.g. Noir Narrator, Warm Host)">
        <button class="sec fit" id="btnVdSave">Save Preset</button>
      </div>
      <div class="chips" id="vdPresetList"></div>

      <label>Text to Synthesize</label>
      <textarea id="ttsText">Welcome to llama-voice.cpp. Everything you hear is running locally on your own GPU with zero Python dependencies.</textarea>
      <div class="chips">
        <span class="chip" data-cue="(laugh)">+ (laugh)</span>
        <span class="chip" data-cue="(sigh)">+ (sigh)</span>
        <span class="chip" data-cue="(clears throat)">+ (clears throat)</span>
        <span class="chip" data-cue="(chuckle)">+ (chuckle)</span>
        <span class="chip" data-preset="smith_breeze">Agent Smith</span>
        <span class="chip" data-preset="breeze_laugh">Breeze Laugh</span>
        <span class="chip" data-preset="breeze_whisper">Breeze Whisper</span>
        <span class="chip" data-preset="qwen_inst">Qwen3 Instruct</span>
        <span class="chip" data-preset="en">EN Sample</span>
        <span class="chip" data-preset="prose">Spoken Prose + IPA</span>
        <span class="chip" data-preset="fr">FR (ff_siwis)</span>
        <span class="chip" data-preset="es">ES (ef_dora)</span>
        <span class="chip" data-preset="it">IT (if_sara)</span>
        <span class="chip" data-preset="pt">PT-BR (pf_dora)</span>
      </div>
      <div style="font-size:11.5px;color:var(--mut);margin-top:6px">Tip: override any word inline with <code>[word](/ipa/|respelling)</code> or manage global rules below.</div>

      <div class="row" style="margin-top:12px">
        <button class="btn fit" id="btnSynth">Synthesize Speech</button>
        <span id="ttsStats" class="pill">Idle</span>
      </div>
      <audio id="ttsAudio" controls></audio>
    </div>
)LVUI";
        s += R"LVUI(
    <div class="card" style="margin-top:16px">
      <div class="row" style="justify-content:space-between;margin-bottom:6px">
        <h2 style="margin:0">Instant Zero-Python Voice Cloning (<code>/v1/audio/voices/clone</code>)</h2>
        <span id="cloneAvail" class="pill">Checking...</span>
      </div>
      <p class="sub">Upload or record 3 to 12 seconds of clean speech to clone any voice natively on Vulkan/Metal (0 MB idle VRAM, auto-transcribed via STT when transcript is left blank).</p>
      <div class="row">
        <div>
          <label>New Voice Name</label>
          <input id="cloneName" type="text" placeholder="e.g. narrator, friend" autocomplete="off">
        </div>
        <div>
          <label>Reference Audio (WAV/FLAC/MP3/Opus)</label>
          <input id="cloneFile" type="file" accept="audio/*">
        </div>
        <div>
          <label>Transcript (optional, auto-STT)</label>
          <input id="cloneTranscript" type="text" placeholder="Leave blank to auto-transcribe">
        </div>
      </div>
      <div class="row" style="margin-top:12px">
        <button class="btn fit" id="btnCloneGo">Clone File</button>
        <button class="sec fit" id="btnCloneRec">Record 5s Mic &amp; Clone</button>
        <span id="cloneStats" class="pill">Ready</span>
      </div>
    </div>

    <div class="card" style="margin-top:16px">
      <div class="row" style="justify-content:space-between;margin-bottom:6px">
        <h2 style="margin:0">Custom Pronunciations (<code>/v1/pronunciations</code>)</h2>
        <span id="pronCount" class="pill">0 rules</span>
      </div>
      <p class="sub">Override names, brands, or jargon across Kokoro-82M (exact IPA), Kale-Nano (exact IPA), and Reverb-TTS (phonetic respelling) with 0 VRAM and 0 LLM context tokens.</p>
      <div class="row">
        <div>
          <label>Word</label>
          <input id="pronWord" type="text" placeholder="e.g. Arifi or ecobee" autocomplete="off">
        </div>
        <div>
          <label>IPA (Kokoro / Kale)</label>
          <input id="pronIpa" type="text" placeholder="e.g. ˈiːkoʊbiː" autocomplete="off">
        </div>
        <div>
          <label>Phonetic Respelling (Reverb)</label>
          <input id="pronSay" type="text" placeholder="e.g. ee-co-bee" autocomplete="off">
        </div>
      </div>
      <div class="row" style="margin-top:10px">
        <button class="btn fit" id="btnPronAdd">Save Rule</button>
        <button class="sec fit" id="btnPronRefresh">Refresh</button>
        <span id="pronStats" class="pill">Ready</span>
      </div>
      <div id="pronList" style="margin-top:10px;display:flex;flex-wrap:wrap;gap:6px"></div>
    </div>
  </section>

  <!-- TAB 4: TRANSCRIBE & DIARIZE -->
  <section id="tab-stt" class="pane">
    <div class="card">
      <h2>Transcribe &amp; Speaker Diarize</h2>
      <p class="sub">Upload WAV/FLAC/MP3/Opus or record from your mic for Cohere Transcribe 2.0 / Whisper / Moonshine STT with optional multi-speaker WeSpeaker diarization.</p>

      <div class="row">
        <div>
          <label>Audio File</label>
          <input id="sttFile" type="file" accept="audio/*">
        </div>
        <div>
          <label>Output Format</label>
          <select id="sttFmt">
            <option value="json">JSON (+ Speaker ID)</option>
            <option value="verbose_json">Verbose JSON (Timestamps)</option>
            <option value="srt">SRT Subtitles</option>
            <option value="vtt">WebVTT Subtitles</option>
            <option value="text">Plain Text</option>
          </select>
        </div>
        <div>
          <label>Language</label>
          <input id="sttLang" type="text" value="en" placeholder="en, fr, es, de...">
        </div>
        <div>
          <label>Hotwords (optional CSV)</label>
          <input id="sttHotwords" type="text" placeholder="e.g. Ecobee, Arifi, Kokoro">
        </div>
      </div>

      <div class="row" style="margin:12px 0">
        <label class="fit" style="display:flex;align-items:center;gap:6px;margin:0;cursor:pointer">
          <input id="sttDiar" type="checkbox"> Multi-Speaker Diarization
        </label>
        <label class="fit" style="display:flex;align-items:center;gap:6px;margin:0;cursor:pointer">
          <input id="sttClean" type="checkbox"> Clean Dictation (strip fillers)
        </label>
        <button class="btn fit" id="btnSttRun">Transcribe File</button>
        <button class="sec fit" id="btnSttRec">Record Mic &amp; Transcribe</button>
        <button class="sec fit" id="btnSttDl" style="display:none">Download</button>
        <span id="sttStats" class="pill">Ready</span>
      </div>

      <div id="sttOut" class="mono-out">Transcription output will appear here...</div>
    </div>

    <div class="grid2" style="margin-top:16px">
      <div class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:6px">
          <h2 style="margin:0">Nemotron-3 Neural Diarizer (<code>/v1/audio/diarize</code>)</h2>
          <span id="diarAvail" class="pill">Checking...</span>
        </div>
        <p class="sub">Overlap-aware 4-speaker Sortformer diarization (Engine #18). Outputs JSON segments, RTTM, or SRT.</p>
        <div class="row">
          <div>
            <label>Meeting Audio (or reuses file above)</label>
            <input id="diarFile" type="file" accept="audio/*">
          </div>
          <div>
            <label>Latency Preset</label>
            <select id="diarMode">
              <option value="offline">Offline (Best)</option>
              <option value="streaming">Streaming (1.04 s)</option>
              <option value="low_latency">Low Latency (0.32 s)</option>
            </select>
          </div>
          <div>
            <label>Format</label>
            <select id="diarFmt">
              <option value="json">JSON</option>
              <option value="rttm">RTTM</option>
              <option value="srt">SRT</option>
            </select>
          </div>
        </div>
        <div class="row" style="margin:10px 0">
          <button class="btn fit" id="btnDiarRun">Diarize Audio</button>
          <span id="diarStats" class="pill">Ready</span>
        </div>
        <div id="diarOut" class="mono-out" style="min-height:95px">Diarization timeline will appear here...</div>
      </div>

      <div class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:6px">
          <h2 style="margin:0">VoxLock Target Speaker Isolation (<code>/v1/audio/isolate</code>)</h2>
          <span id="vlAvail" class="pill">Checking...</span>
        </div>
        <p class="sub">Zero-VRAM CPU AVX-512 target speaker extraction (Engine #19): lock onto one voice and suppress overlapping speakers.</p>
        <div class="row">
          <div>
            <label>Target Speaker Name</label>
            <input id="vlSpeaker" type="text" value="target" placeholder="e.g. ahmed, guest">
          </div>
          <div>
            <label>1. Reference Voice (3-10 s)</label>
            <input id="vlRefFile" type="file" accept="audio/*">
          </div>
        </div>
        <div class="row" style="margin:8px 0">
          <button class="sec fit" id="btnVlEnroll">Enroll Target</button>
          <span id="vlEnrollStats" class="pill">No target enrolled yet</span>
        </div>
        <div class="row">
          <div>
            <label>2. Multi-Speaker / Noisy Mixture</label>
            <input id="vlMixFile" type="file" accept="audio/*">
          </div>
          <div class="fit" style="padding-top:22px">
            <button class="btn fit" id="btnVlRun">Isolate Target</button>
          </div>
        </div>
        <div class="row" style="margin-top:8px"><span id="vlStats" class="pill">Ready</span></div>
        <audio id="vlOutAudio" controls></audio>
      </div>
    </div>
  </section>

  <!-- TAB 5: DENOISE, SOFTWARE AEC & SMART-HOME CONTEXT LAB -->
  <section id="tab-lab" class="pane">
    <div class="grid2">
      <div class="card">
        <h2>Neural Speech Denoiser (<code>/v1/audio/denoise</code>)</h2>
        <p class="sub">Pure C++20 SIMD DPDFNet (8/16/48 kHz HR, 0 VRAM) or Voice Isolator. Compare noisy original vs cleaned speech side by side.</p>
        <div class="row">
          <div>
            <label>Noisy Audio File</label>
            <input id="denFile" type="file" accept="audio/*">
          </div>
          <div>
            <label>Blend (<span id="denBlendVal">1.00</span>)</label>
            <input id="denBlend" type="range" min="0.1" max="1.0" step="0.05" value="1.0" style="width:100%">
          </div>
          <div>
            <label>Attn Limit</label>
            <select id="denAttn">
              <option value="">Unlimited</option>
              <option value="18">18 dB</option>
              <option value="12">12 dB (Natural)</option>
            </select>
          </div>
        </div>
        <div class="row" style="margin:12px 0">
          <label class="fit" style="display:flex;align-items:center;gap:6px;margin:0;cursor:pointer">
            <input id="denNatural" type="checkbox" checked> Natural Mode (Zero-Metallic)
          </label>
          <button class="btn fit" id="btnDenRun">Denoise File</button>
          <button class="sec fit" id="btnDenRec">Record Mic &amp; Denoise</button>
          <span id="denStats" class="pill">Ready</span>
        </div>
        <label>Original Audio</label>
        <audio id="denOrigAudio" controls></audio>
        <label style="margin-top:8px">Cleaned Audio</label>
        <audio id="denCleanAudio" controls></audio>
      </div>

      <div class="card">
        <h2>Software Echo Cancellation (<code>/v1/audio/aec</code>)</h2>
        <p class="sub">Zero-VRAM C++20 PBFDAF AEC with GCC-PHAT delay lock (up to 1000 ms for Bluetooth speakers).</p>
        <div class="row">
          <div>
            <label>Mic Recording (Echo + Voice)</label>
            <input id="aecMicFile" type="file" accept="audio/*">
          </div>
          <div>
            <label>Speaker Reference Audio</label>
            <input id="aecRefFile" type="file" accept="audio/*">
          </div>
        </div>
        <div class="row" style="margin:12px 0">
          <label class="fit" style="display:flex;align-items:center;gap:6px;margin:0;cursor:pointer">
            <input id="aecCascade" type="checkbox"> Cascade DPDFNet Denoise
          </label>
          <button class="btn fit" id="btnAecRun">Cancel Echo</button>
          <span id="aecStats" class="pill">Ready</span>
        </div>
        <audio id="aecOutAudio" controls></audio>

        <div style="margin-top:18px;border-top:1px solid var(--border);padding-top:14px">
          <div class="row" style="justify-content:space-between;margin-bottom:6px">
            <h2 style="margin:0">Live Wake &amp; Speaker Context</h2>
            <button class="sec fit" id="btnCtxRefresh">Refresh</button>
          </div>
          <div id="ctxOut" class="mono-out" style="min-height:90px">Polling /v1/voice/context...</div>
          <label style="margin-top:12px">Recent Wake &amp; Stage-2 Decisions (<code>/v1/wake/events</code>)</label>
          <div id="wakeEvOut" class="mono-out" style="min-height:110px;max-height:220px;overflow:auto">Loading recent wake events...</div>
        </div>
      </div>
    </div>

    <div class="card" style="margin-top:16px">
      <div class="row" style="justify-content:space-between;margin-bottom:6px">
        <h2 style="margin:0">Live Wake &amp; Wyoming ASR Diagnostics (<code>/v1/wake/recent</code>)</h2>
        <div class="row fit">
          <span class="chip on" data-wkind="">All</span>
          <span class="chip" data-wkind="wake">Wake</span>
          <span class="chip" data-wkind="asr">ASR</span>
          <button class="sec fit" id="btnRecentRefresh">Refresh</button>
        </div>
      </div>
      <div class="pills" id="wakeStatsPills" style="margin-bottom:10px">
        <span class="pill">Loading /v1/wake/stats...</span>
      </div>
      <div id="wakeRecentOut" class="mono-out" style="min-height:120px;max-height:260px;overflow:auto">No wake or ASR turns recorded yet.</div>
    </div>
  </section>
)LVUI";
        s += R"LVUI(  <!-- TAB: LIVE DIARIZE (real-time speaker-attributed streaming transcription) -->
  <section id="tab-diar" class="pane">
    <div class="card">
      <h2>Live Diarize <code>/v1/audio/diarize/stream</code></h2>
      <p class="sub">On-prem real-time speaker-attributed transcription. Stream your microphone or any local audio file; each speaker turn is labelled live with enrolled names or guest IDs.</p>
      <div class="ld-strip">
        <button class="btn fit" id="ldMic">Start Mic Stream</button>
        <button class="sec fit" id="ldFileBtn">Stream WAV File</button>
        <input type="file" id="ldFile" accept="audio/*,.wav" hidden>
        <select id="ldSpeed" title="File streaming speed"><option value="1">1x Real-Time</option><option value="4">Fast 4x</option></select>
        <span class="ld-sep"></span>
        <select id="ldLang" title="Language"><option value="auto">auto</option><option>en</option><option>fr</option><option>es</option><option>de</option><option>it</option><option>pt</option><option>ar</option><option>zh</option><option>ja</option><option>ko</option><option>nl</option><option>pl</option><option>vi</option><option>el</option></select>
        <select id="ldLatSel" title="Latency preset"><option value="low">low latency</option><option value="balanced" selected>balanced</option><option value="accurate">accurate</option></select>
        <label class="ld-chk"><input type="checkbox" id="ldDenoise" checked> DPDFNet Denoise</label>
        <label class="ld-chk"><input type="checkbox" id="ldGuest" checked> Auto-Guest</label>
      </div>
      <div class="ld-stat">
        <span class="pill" id="ldState">Stopped</span>
        <span class="pill" id="ldClock">Audio <b>00:00</b></span>
        <span class="pill" id="ldNspk"><b>0</b> speakers</span>
        <span class="pill" id="ldLag">Latency <b>--</b></span>
        <span class="note" id="ldNote" style="margin:0"></span>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <h2>Speaker-Attributed Transcript</h2>
      <div class="ld-feed" id="ldFeed"><div class="ld-empty" id="ldEmpty">No transcript yet. Press Start Mic Stream, or pick a WAV file to stream it live and watch each speaker turn appear.</div></div>
    </div>
    <div class="card" style="margin-top:16px">
      <div class="row" style="justify-content:space-between;margin-bottom:8px">
        <h2 style="margin:0">Speaker Activity Timeline</h2>
        <select id="ldWin" class="fit" style="width:auto" title="Visible time window"><option value="15">Last 15 s</option><option value="30" selected>Last 30 s</option><option value="60">Last 60 s</option><option value="full">Full session</option></select>
      </div>
      <canvas id="ldCanvas" class="ld-tl" height="120"></canvas>
      <p class="note">Hover a lane to highlight that speaker in the transcript. Click a lane to pin the highlight.</p>
      <div class="ld-bar">
        <button class="sec fit" id="ldSrt">Download SRT</button>
        <button class="sec fit" id="ldVtt">Download VTT</button>
        <button class="sec fit" id="ldJson">Download JSON</button>
        <button class="sec fit" id="ldCopy">Copy Transcript</button>
        <span class="grow" style="flex:1"></span>
        <button class="danger fit" id="ldClear">Clear</button>
      </div>
    </div>
  </section>

  <!-- TAB 7: FULL-DUPLEX EDGEIN-OMNI + HYBRID CLONED VOICE TALK -->
  <section id="tab-duplex" class="pane">
    <style>
      .dx-grid{display:grid;grid-template-columns:1.3fr .9fr;gap:16px}
      @media(max-width:900px){.dx-grid{grid-template-columns:1fr}}
      .dx-track{display:flex;align-items:center;gap:14px;background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:14px;padding:12px 14px;margin-bottom:10px}
      .dx-orb{width:38px;height:38px;border-radius:50%;flex:none;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;color:#fff;box-shadow:0 0 18px rgba(0,0,0,.35)}
      .dx-orb.you{background:radial-gradient(circle at 35% 30%,#6ee7b7,#059669)}
      .dx-orb.ai{background:radial-gradient(circle at 35% 30%,#fdba74,#ea580c)}
      .dx-cv{flex:1;min-width:0;width:100%;height:56px;display:block;border-radius:8px;background:rgba(0,0,0,.22)}
      .dx-bars{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px}
      .dx-bar{background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:10px;padding:7px 9px;font-size:12px}
      .dx-bar-track{height:6px;background:rgba(255,255,255,.08);border-radius:4px;overflow:hidden;margin-top:5px}
      .dx-bar-fill{height:100%;width:0%;background:var(--accent);transition:width .12s}
      .dx-chat{max-height:360px;overflow-y:auto;display:flex;flex-direction:column;gap:8px;padding:4px 2px}
      .dx-msg{padding:10px 12px;border-radius:12px;font-size:13.5px;line-height:1.45;border:1px solid var(--border)}
      .dx-msg.u{background:rgba(16,185,129,.12);border-color:rgba(16,185,129,.35);align-self:flex-end;max-width:86%}
      .dx-msg.a{background:rgba(249,115,22,.10);border-color:rgba(249,115,22,.32);align-self:flex-start;max-width:90%}
      .dx-meta{font-size:11px;color:var(--muted);margin-bottom:3px}
    </style>
    <div class="dx-grid">
      <div class="card">
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
          <div>
            <h2 style="margin:0">Full-Duplex Talk (EdgeIn-Omni-2B + Cloned Voices)</h2>
            <p class="sub" style="margin:4px 0 0">Live 160 ms neural turn-taking: talk naturally, interrupt mid-sentence, or say "yeah / uh-huh" without cutting the AI off.</p>
          </div>
          <span class="pill" id="dxStatus">Idle</span>
        </div>

        <div class="row" style="margin-bottom:12px">
          <div>
            <label for="dxVoice">Voice Output</label>
            <select id="dxVoice">
              <option value="edgein">EdgeIn Native (~70 ms, built-in voice)</option>
              <option value="jarvis_studio">Jarvis (Fast OmniVoice)</option>
              <option value="joker">Joker (Fast OmniVoice)</option>
              <option value="atlas">Atlas (Fast broadcast baritone)</option>
              <option value="dimitri">Dimitri (Fast French narrator)</option>
              <option value="smith">Agent Smith (Fast OmniVoice)</option>
              <option value="noir">Noir (Fast OmniVoice)</option>
              <option value="hal9000">HAL 9000 (Fast OmniVoice)</option>
            </select>
          </div>
          <div>
            <label for="dxBrain">Thinking Brain</label>
            <select id="dxBrain">
              <option value="auto">Auto (Instant EdgeIn + Web/Home Agent)</option>
              <option value="edgein">EdgeIn-2B Only (Instant local omni)</option>
              <option value="agent">Jarvis Agent Always (Web Search + Home + Memory)</option>
              <option value="llm">Qwen4-35B (:8080 direct LLM)</option>
            </select>
          </div>
          <div>
            <label for="dxMicSrc">Microphone</label>
            <select id="dxMicSrc">
              <option value="tap">Room ReSpeaker Mic (live tap)</option>
              <option value="browser">Browser Mic (headset / laptop)</option>
            </select>
          </div>
        </div>

        <div class="dx-track">
          <div class="dx-orb you">YOU</div>
          <canvas id="dxCvYou" class="dx-cv" width="520" height="56"></canvas>
        </div>
        <div class="dx-track">
          <div class="dx-orb ai" id="dxAiOrb">AI</div>
          <canvas id="dxCvAi" class="dx-cv" width="520" height="56"></canvas>
        </div>

        <div class="row" style="margin-top:12px;gap:8px;align-items:center">
          <button class="fit" id="dxBtnCall" style="min-width:140px">Start Call</button>
          <button class="sec fit" id="dxBtnStop" disabled>Stop Speaking</button>
          <button class="sec fit" id="dxBtnClear">Clear Chat</button>
          <label class="fit" style="display:flex;align-items:center;gap:6px;margin:0;cursor:pointer;font-size:12px" title="Blocks open-air speaker echo from interrupting AI; uses your enrolled voiceprint for barge-in">
            <input type="checkbox" id="dxEchoGuard" checked style="width:auto"> Room Speaker Echo Guard
          </label>
          <span class="pill" id="dxTickPill">Tick: -- ms</span>
          <span class="pill" id="dxDecPill">Decision: --</span>
        </div>

        <div class="dx-bars" id="dxBars">
          <div class="dx-bar"><div>Silence <b id="dxP0">0%</b></div><div class="dx-bar-track"><div class="dx-bar-fill" id="dxF0"></div></div></div>
          <div class="dx-bar"><div>Speaking <b id="dxP1">0%</b></div><div class="dx-bar-track"><div class="dx-bar-fill" id="dxF1" style="background:#10b981"></div></div></div>
          <div class="dx-bar"><div>End of Turn <b id="dxP2">0%</b></div><div class="dx-bar-track"><div class="dx-bar-fill" id="dxF2" style="background:#38bdf8"></div></div></div>
          <div class="dx-bar"><div>Backchannel <b id="dxP3">0%</b></div><div class="dx-bar-track"><div class="dx-bar-fill" id="dxF3" style="background:#a78bfa"></div></div></div>
          <div class="dx-bar"><div>Interrupt <b id="dxP4">0%</b></div><div class="dx-bar-track"><div class="dx-bar-fill" id="dxF4" style="background:#f97316"></div></div></div>
          <div class="dx-bar"><div>Noise / Echo <b id="dxP5">0%</b></div><div class="dx-bar-track"><div class="dx-bar-fill" id="dxF5" style="background:#64748b"></div></div></div>
        </div>

        <div class="row" style="margin-top:12px;gap:8px">
          <input id="dxTextIn" type="text" placeholder="Or type a quick message and press Send to test any voice immediately...">
          <button class="sec fit" id="dxBtnSend">Send Text</button>
        </div>
        <p class="note" id="dxNote" style="margin-top:8px">Ready. Use headphones or keep speaker volume moderate for cleanest live barge-in testing.</p>
      </div>

      <div class="card">
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:8px">
          <h2 style="margin:0">Live Conversation</h2>
          <span class="pill" id="dxModePill">edgein / edgein</span>
        </div>
        <div class="dx-chat" id="dxChat">
          <div class="note">Press Start Call and speak naturally, or type a message on the left.</div>
        </div>
      </div>
    </div>
  </section>

</main>
)LVUI";

        s += R"LVUI(<script>
(() => {
  const $ = id => document.getElementById(id);
  let healthData = null, speakerData = null, engFilter = 'all';
  let enrollStep = 0; // 0..4 = guided prompts, 5 = live test

  // Tabs (supports ?tab=live|tts|stt|lab|enroll and defaults to TTS Studio on public HF Spaces)
  function activateTab(name) {
    const btn = document.querySelector(`.tab[data-tab="${name}"]`);
    const pane = $('tab-' + name);
    if (!btn || !pane) return;
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.pane').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    pane.classList.add('active');
  }
  document.querySelectorAll('.tab').forEach(btn => btn.onclick = () => activateTab(btn.dataset.tab));
  const initTab = new URLSearchParams(location.search).get('tab') || (location.hostname.endsWith('.hf.space') ? 'tts' : '');
  if (initTab) activateTab(initTab);

  // Encode mono Float32Array @ srcRate -> 16 kHz PCM16 WAV Blob
  function encodeWav16k(chunks, srcRate) {
    let total = 0;
    for (const c of chunks) total += c.length;
    const merged = new Float32Array(total);
    let off = 0;
    for (const c of chunks) { merged.set(c, off); off += c.length; }
    const dstLen = Math.max(1, Math.round(total * 16000 / srcRate));
    const pcm = new Int16Array(dstLen);
    for (let i = 0; i < dstLen; i++) {
      const p = i * srcRate / 16000;
      const i0 = Math.min(total - 1, Math.floor(p));
      const i1 = Math.min(total - 1, i0 + 1);
      const fr = p - i0;
      const v = Math.max(-1, Math.min(1, merged[i0] * (1 - fr) + merged[i1] * fr));
      pcm[i] = v < 0 ? v * 32768 : v * 32767;
    }
    const buf = new ArrayBuffer(44 + pcm.byteLength);
    const dv = new DataView(buf);
    const wStr = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
    wStr(0, 'RIFF'); dv.setUint32(4, 36 + pcm.byteLength, true); wStr(8, 'WAVE');
    wStr(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
    dv.setUint32(24, 16000, true); dv.setUint32(28, 32000, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
    wStr(36, 'data'); dv.setUint32(40, pcm.byteLength, true);
    new Int16Array(buf, 44).set(pcm);
    return new Blob([buf], { type: 'audio/wav' });
  }

  // Reusable mic recorder returning a 16 kHz WAV Blob
  function createMicRecorder(onLevel) {
    let ctx, stream, src, proc, chunks = [], t0 = 0;
    return {
      active: false,
      async start() {
        stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } });
        ctx = new (window.AudioContext || window.webkitAudioContext)();
        src = ctx.createMediaStreamSource(stream);
        proc = ctx.createScriptProcessor(2048, 1, 1);
        chunks = [];
        t0 = performance.now();
        proc.onaudioprocess = e => {
          const d = e.inputBuffer.getChannelData(0);
          chunks.push(new Float32Array(d));
          let s = 0;
          for (let i = 0; i < d.length; i++) s += d[i] * d[i];
          const rms = Math.sqrt(s / d.length);
          if (onLevel) onLevel(Math.min(1, rms * 5.5), (performance.now() - t0) / 1000);
        };
        src.connect(proc); proc.connect(ctx.destination);
        this.active = true;
      },
      async stop() {
        this.active = false;
        const sr = ctx ? ctx.sampleRate : 16000;
        if (proc) proc.disconnect();
        if (src) src.disconnect();
        if (stream) stream.getTracks().forEach(t => t.stop());
        if (ctx) await ctx.close();
        return encodeWav16k(chunks, sr);
      }
    };
  }

  // Health & voice list polling
  async function refreshHealth() {
    try {
      const h = await (await fetch('/health')).json();
      healthData = h;
      if (h.edgein_enabled && !initTab && !window._dxAutoInit && !h.stt_enabled && !h.reverb_enabled) {
        window._dxAutoInit = true;
        activateTab('duplex');
      }
      $('hDot').className = 'dot' + (h.gpu_sleeping ? ' sleep' : '');
      const engs = (h.loaded_engines || []).join(', ') || 'sleeping';
      $('healthPills').innerHTML = [
        `<span class="pill acc"><b>${h.backend}</b>${h.gpu_sleeping ? ' (sleeping)' : ''}</span>`,
        h.stt_backend && h.stt_backend !== 'none' ? `<span class="pill">STT <b>${h.stt_backend.toUpperCase()}</b></span>` : ``,
        h.vad_enabled ? `<span class="pill ok">Silero VAD v5</span>` : `<span class="pill">RMS VAD</span>`,
        `<span class="pill">Voices <b>${(h.voices || []).length}</b></span>`,
        `<span class="pill">People <b>${(h.enrolled_speakers || []).length}</b></span>`,
        `<span class="pill" title="Live host RSS (VmRSS) | Peak (VmHWM): ${Math.round(h.peak_rss_mb || 0)} MB | GPU scratch: ${Math.round(h.gpu_scratch_mb || 0)} MB">RSS <b>${Math.round((h.rss_mb > 0 ? h.rss_mb : h.peak_rss_mb) || 0)} MB</b></span>`,
        h.wake_prewarm_enabled ? `<span class="pill ok" title="Wake-word pre-warm checks: ${h.wake_prewarm_checks || 0}, wakes: ${h.wake_prewarm_wakes || 0}">Wake Prewarm</span>` : ``,
        h.cpu_affinity ? `<span class="pill">CPU Pin <b>${h.cpu_affinity}</b></span>` : ``,
        h.kokoro_lazy ? `<span class="pill ok" title="Kokoro-82M voices indexed at 0 idle RAM/VRAM and auto-evicted when idle">Kokoro Lazy</span>` : ``,
        h.breeze_tts_enabled ? `<span class="pill ${h.breeze_tts_loaded ? 'ok' : ''}">Breeze-TTS-2 ${h.breeze_tts_loaded ? 'HOT' : 'lazy'}</span>` : ``,
        h.qwen3_tts_enabled ? `<span class="pill ${h.qwen3_tts_loaded ? 'ok' : ''}">Qwen3-TTS ${h.qwen3_tts_loaded ? 'HOT' : 'lazy'}</span>` : ``,
        h.voxlock_enabled ? `<span class="pill ok" title="Wake VoxLock mode: ${h.wake_voxlock_mode || 'off'} (wins=${h.wake_voxlock_wins || 0})">VoxLock <b>${h.wake_voxlock_mode || 'ready'}</b></span>` : ``,
        h.diarizer_enabled ? `<span class="pill ok">Nemotron Diar</span>` : ``,
        h.srota_turn_enabled ? `<span class="pill ok">Srota-Turn</span>` : ``,
        (h.wake_custom_phrases && h.wake_custom_phrases.length) ? `<span class="pill acc">Wake: <b>${escHtml(h.wake_custom_phrases.join(', '))}</b></span>` : ``,
        `<span class="pill">Hot: <b>${engs}</b></span>`
      ].filter(Boolean).join('');
      if ($('diarAvail')) {
        $('diarAvail').className = 'pill ' + (h.diarizer_enabled ? 'ok' : '');
        $('diarAvail').textContent = h.diarizer_enabled ? `Ready (${h.diarizer_backend || 'CPU'})` : 'Pass --diarizer <nemotron-3-diarization.gguf>';
      }
      if ($('vlAvail')) {
        $('vlAvail').className = 'pill ' + (h.voxlock_enabled ? 'ok' : '');
        $('vlAvail').textContent = h.voxlock_enabled ? `Ready (CPU AVX-512, wake=${h.wake_voxlock_mode || 'off'})` : 'Pass --voxlock <voxlock-q8_0.gguf>';
      }
      if ($('liveBridgePill')) {
        $('liveBridgePill').className = 'pill ' + (h.llm_bridge_enabled ? 'ok' : '');
        $('liveBridgePill').textContent = h.llm_bridge_enabled ? 'LLM Bridge: connected' : 'LLM Bridge: echo/TTS mode (pass --llm-url for chat)';
      }
      populateVoices(h.voices || [], h.default_voice);
      if ($('cloneAvail')) {
        $('cloneAvail').className = 'pill ' + (h.clone_enabled ? 'ok' : '');
        $('cloneAvail').textContent = h.clone_enabled ? 'On-Demand Ready (0 MB idle VRAM)' : 'Pass --clone-encoder <higgs-encoder.gguf>';
      }
    } catch (e) {
      $('healthPills').innerHTML = `<span class="pill">Offline</span>`;
    }
  }

  function populateVoices(voices, defVoice) {
    const selT = $('ttsVoice'), selL = $('liveVoice');
    const prevT = selT.value, prevL = selL.value;
    const filtered = voices.filter(v => engFilter === 'all' || v.engine === engFilter);
    const makeOpts = list => list.map(v => `<option value="${v.name}">${v.name} (${v.engine}${v.language ? ', ' + v.language : ''})</option>`).join('');
    selT.innerHTML = makeOpts(filtered);
    if (prevT && filtered.some(v => v.name === prevT)) selT.value = prevT;
    else if (defVoice && filtered.some(v => v.name === defVoice)) selT.value = defVoice;
    if (!selL.options.length || selL.options.length !== voices.length) {
      selL.innerHTML = makeOpts(voices);
      if (prevL && voices.some(v => v.name === prevL)) selL.value = prevL;
      else if (defVoice) selL.value = defVoice;
    }
  }

  // Guided Enrollment UI
)LVUI";
        s += R"LVUI(  function renderWizard() {
    const prompts = (speakerData && speakerData.prompts) || [];
    const bars = $('stepBars').children;
    for (let i = 0; i < bars.length; i++) {
      bars[i].className = 'st' + (i < enrollStep ? ' done' : (i === enrollStep ? ' cur' : ''));
    }
    if (enrollStep < prompts.length) {
      const p = prompts[enrollStep];
      $('pMeta').textContent = `STEP ${p.step} OF ${prompts.length}: ${p.title}`;
      $('pStyle').textContent = p.style;
      $('pText').textContent = `"${p.text}"`;
    } else {
      $('pMeta').textContent = `STEP 6: LIVE VERIFICATION TEST`;
      $('pStyle').textContent = `Speak any natural sentence to confirm the system recognizes your voice!`;
      $('pText').textContent = `"Hey, check my schedule for tomorrow and turn on the studio lights."`;
    }
  }

  async function refreshSpeakers() {
    try {
      speakerData = await (await fetch('/v1/audio/speakers')).json();
      renderWizard();
      const list = speakerData.speakers || [];
      if (!speakerData.speaker_id_enabled) {
        $('spkList').innerHTML = `<div class="fb show warn">Speaker ID is not enabled on this server. Launch with <code>--speaker-id models/wespeaker-resnet34-f16.gguf</code>.</div>`;
        return;
      }
      if (!list.length) {
        $('spkList').innerHTML = `<div class="note">No voices enrolled yet. Complete the 5 guided prompts on the left to add your first person!</div>`;
        return;
      }
      $('spkList').innerHTML = list.map(s => {
        const c = s.card || {};
        const role = c.relationship ? ` <span class="badge">${escHtml(c.relationship)}</span>` : '';
        const adp = s.adapted_samples ? ` · +${s.adapted_samples} room` : '';
        const notes = c.notes ? `<div class="spk-meta">${escHtml(c.notes)}</div>` : '';
        const qn = s.name.replace(/'/g, "\\'");
        return `
        <div class="spk-item">
          <div>
            <div class="spk-name">${escHtml(c.display_name || s.name)}${role}</div>
            <div class="spk-meta">${s.samples} takes${adp} · consistency ${Math.round((s.mean_consistency || 1) * 100)}% · thresh ${(s.threshold || 0.42).toFixed(2)}</div>
            ${notes}
          </div>
          <div class="row fit">
            <button class="sec fit" onclick="window._viewMemory('${qn}')">Memory</button>
            <button class="sec fit" onclick="window._editCard('${qn}')">Card</button>
            <button class="sec fit" onclick="window._addSamples('${qn}')">+ Train</button>
            <button class="danger fit" onclick="window._delSpeaker('${qn}')">Remove</button>
          </div>
        </div>`;
      }).join('');
    } catch (e) {}
  }

  window._editCard = async name => {
    const cur = ((speakerData && speakerData.speakers) || []).find(s => s.name === name) || {};
    const c = cur.card || {};
    const rel = prompt(`Relationship / role for ${name} (e.g. owner, sister, guest):`, c.relationship || '');
    if (rel === null) return;
    const notes = prompt(`Notes for ${name} (language, preferences, context for the assistant):`, c.notes || '');
    if (notes === null) return;
    await fetch('/v1/audio/speakers/card', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, relationship: rel.trim(), notes: notes.trim() })
    });
    refreshSpeakers(); refreshHealth();
  };

  window._addSamples = name => {
    $('enrollName').value = name;
    enrollStep = 0;
    renderWizard();
    showFb($('enrollFeedback'), 'ok', `Adding extra calibration samples to ${name} (keeping existing voiceprint).`);
  };
  window._delSpeaker = async name => {
    await fetch('/v1/audio/speakers?name=' + encodeURIComponent(name), { method: 'DELETE' });
    refreshSpeakers(); refreshHealth();
  };

  function showFb(el, cls, html) {
    el.className = 'fb show ' + cls;
    el.innerHTML = html;
  }

  async function submitEnrollBlob(blob, forceVerify) {
    const isTest = forceVerify || enrollStep >= 5;
    if (isTest) {
      const r = await (await fetch('/v1/audio/speakers/verify', { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: blob })).json();
      const target = forceVerify ? $('verifyBox') : $('enrollFeedback');
      if (r.matched) {
        const runner = r.runner_up ? ` · runner-up ${r.runner_up} (${Math.round(r.runner_up_score * 100)}%)` : '';
        showFb(target, 'ok', `<b>Recognized: ${r.speaker}</b>: confidence <b>${Math.round(r.score * 100)}%</b> · margin +${Math.round(r.margin * 100)}%${runner} (${r.infer_ms.toFixed(1)} ms)`);
      } else {
        showFb(target, 'warn', `<b>Not recognized</b>: ${r.tip || 'Below confidence threshold'} (best ${Math.round((r.score || 0) * 100)}%)`);
      }
      return;
    }
    const name = $('enrollName').value.trim();
    if (!name) {
      showFb($('enrollFeedback'), 'warn', 'Please enter the person\'s name above before recording.');
      return;
    }
    const reset = (enrollStep === 0 && !(speakerData.speakers || []).some(s => s.name === name)) ? '1' : '0';
    const r = await (await fetch(`/v1/audio/speakers/enroll-step?name=${encodeURIComponent(name)}&reset=${reset}`, {
      method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: blob
    })).json();
    if (r.accepted) {
      showFb($('enrollFeedback'), 'ok', `<b>Captured ${r.samples_collected}/5 ✓</b> · speech ${r.speech_s.toFixed(2)}s · ${r.rms_dbfs.toFixed(1)} dBFS · consistency ${Math.round(r.consistency * 100)}% (${r.infer_ms.toFixed(1)} ms)<br>${r.tip}`);
      enrollStep = Math.min(5, enrollStep + 1);
      renderWizard();
      refreshSpeakers(); refreshHealth();
    } else {
      showFb($('enrollFeedback'), 'warn', `<b>Retake needed</b> · speech ${(r.speech_s || 0).toFixed(2)}s · ${(r.rms_dbfs || -96).toFixed(1)} dBFS<br>${r.tip || (r.error && r.error.message) || 'Please try again.'}`);
    }
  }

  let quickVerifyMode = false;
  const enrollMic = createMicRecorder((lvl, sec) => {
    $('enrollMeter').style.width = Math.round(lvl * 100) + '%';
    $('enrollTimer').textContent = `Recording ${sec.toFixed(1)}s: click STOP when done`;
  });

  async function toggleEnrollRec(verifyMode) {
    if (!enrollMic.active) {
      if (!verifyMode && enrollStep < 5 && !$('enrollName').value.trim()) {
        showFb($('enrollFeedback'), 'warn', 'Enter a name first, then press REC.');
        return;
      }
      quickVerifyMode = !!verifyMode;
      try {
        await enrollMic.start();
        $('enrollRing').classList.add('rec');
        $('btnEnrollRec').classList.add('rec');
        $('btnEnrollRec').textContent = 'STOP';
      } catch (e) {
        showFb($('enrollFeedback'), 'err', 'Microphone access blocked by browser (use http://127.0.0.1 or Upload WAV button): ' + e.message);
      }
    } else {
      $('enrollRing').classList.remove('rec');
      $('btnEnrollRec').classList.remove('rec');
      $('btnEnrollRec').textContent = 'REC';
      $('enrollMeter').style.width = '0%';
      $('enrollTimer').textContent = 'Analyzing voiceprint...';
      const wav = await enrollMic.stop();
      await submitEnrollBlob(wav, quickVerifyMode);
      $('enrollTimer').textContent = 'Ready: click REC, speak, click STOP';
    }
  }

  $('btnEnrollRec').onclick = () => toggleEnrollRec(false);
  $('btnQuickVerify').onclick = () => {
    if (!enrollMic.active) showFb($('verifyBox'), 'ok', 'Speak now, then click STOP on the big red button to verify!');
    toggleEnrollRec(true);
  };
  $('btnResetWizard').onclick = () => { enrollStep = 0; renderWizard(); $('enrollFeedback').className = 'fb'; };
  $('enrollFile').onchange = async e => {
    const f = e.target.files[0];
    if (!f) return;
    await submitEnrollBlob(f, false);
    e.target.value = '';
  };

  // TAB 2: LIVE REALTIME VOICE CHAT (/v1/realtime WS)
)LVUI";
        s += R"LVUI(  let ws = null, liveCtx = null, liveStream = null, liveProc = null, playCtx = null, playNext = 0;
  let activeSources = [], curAsstEl = null, curUserEl = null;

  function escHtml(str) {
    return String(str || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function addChat(cls, html) {
    const d = document.createElement('div');
    d.className = 'msg ' + cls;
    d.innerHTML = html;
    $('chatLog').appendChild(d);
    $('chatLog').scrollTop = $('chatLog').scrollHeight;
    return d;
  }

  function stopPlayback() {
    activeSources.forEach(s => { try { s.stop(); } catch (e) {} });
    activeSources = [];
    if (playCtx) playNext = playCtx.currentTime;
  }

  function queuePcm24kBase64(b64) {
    if (!playCtx) playCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const s16 = new Int16Array(bytes.buffer);
    const ab = playCtx.createBuffer(1, s16.length, 24000);
    const ch = ab.getChannelData(0);
    for (let i = 0; i < s16.length; i++) ch[i] = s16[i] / 32768;
    const src = playCtx.createBufferSource();
    src.buffer = ab;
    src.connect(playCtx.destination);
    const startAt = Math.max(playCtx.currentTime + 0.015, playNext);
    src.start(startAt);
    playNext = startAt + ab.duration;
    activeSources.push(src);
    src.onended = () => { activeSources = activeSources.filter(x => x !== src); };
  }

  async function stopLive() {
    if (liveProc) { liveProc.disconnect(); liveProc = null; }
    if (liveStream) { liveStream.getTracks().forEach(t => t.stop()); liveStream = null; }
    if (liveCtx) { await liveCtx.close(); liveCtx = null; }
    if (ws) { ws.close(); ws = null; }
    curUserEl = null;
    curAsstEl = null;
    stopPlayback();
    $('btnWsToggle').textContent = 'Connect & Start Mic';
    $('btnWsCancel').disabled = true;
  }

  function sendLiveSessionUpdate() {
    if (!ws || ws.readyState !== 1) return;
    ws.send(JSON.stringify({
      type: 'session.update',
      voice: $('liveVoice').value,
      input_sample_rate: 16000,
      turn_detection: {
        type: 'server_vad',
        threshold: parseFloat($('liveThresh').value) || 0.45,
        silence_duration_ms: parseInt($('liveSilence').value, 10) || 650,
        smart_eos: $('liveSmartEos').checked,
        turn_style: $('liveTurnStyle').value || 'balanced',
        create_response: true
      }
    }));
  }

  ['liveVoice', 'liveTurnStyle', 'liveSilence', 'liveThresh', 'liveSmartEos'].forEach(id => {
    if ($(id)) $(id).onchange = () => {
      sendLiveSessionUpdate();
      if (ws && ws.readyState === 1 && id === 'liveTurnStyle') {
        addChat('sys', 'Switched TurnController style to: ' + $('liveTurnStyle').value);
      }
    };
  });

  $('btnWsToggle').onclick = async () => {
    if (ws) { await stopLive(); addChat('sys', 'Disconnected.'); return; }
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${location.host}/v1/realtime`);
    $('btnWsToggle').textContent = 'Disconnect';
    $('btnWsCancel').disabled = false;
    ws.onopen = async () => {
      sendLiveSessionUpdate();
      if ($('turnDecisionPill')) {
        $('turnDecisionPill').className = 'pill ok';
        $('turnDecisionPill').textContent = `TurnController: ${$('liveTurnStyle').value} (listening)`;
      }
      addChat('sys', 'Connected to /v1/realtime with server VAD, style=' + $('liveTurnStyle').value + ($('liveSmartEos').checked ? ', Smart-EOS' : '') + ' & FIFO zero-clip barge-in.');
      try {
        liveStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } });
        liveCtx = new (window.AudioContext || window.webkitAudioContext)();
        const src = liveCtx.createMediaStreamSource(liveStream);
        liveProc = liveCtx.createScriptProcessor(2048, 1, 1);
        liveProc.onaudioprocess = e => {
          if (!ws || ws.readyState !== 1) return;
          const inp = e.inputBuffer.getChannelData(0);
          let rmsSum = 0;
          for (let i = 0; i < inp.length; i++) rmsSum += inp[i] * inp[i];
          if ($('liveMeter')) $('liveMeter').style.width = Math.min(100, Math.round(Math.sqrt(rmsSum / inp.length) * 550)) + '%';
          const sr = liveCtx.sampleRate;
          const outLen = Math.max(1, Math.round(inp.length * 16000 / sr));
          const pcm = new Int16Array(outLen);
          for (let i = 0; i < outLen; i++) {
            const p = i * sr / 16000;
            const i0 = Math.min(inp.length - 1, Math.floor(p));
            const v = Math.max(-1, Math.min(1, inp[i0]));
            pcm[i] = v < 0 ? v * 32768 : v * 32767;
          }
          const u8 = new Uint8Array(pcm.buffer);
          let bin = '';
          for (let i = 0; i < u8.length; i++) bin += String.fromCharCode(u8[i]);
          ws.send(JSON.stringify({ type: 'input_audio_buffer.append', audio: btoa(bin) }));
        };
        src.connect(liveProc); liveProc.connect(liveCtx.destination);
      } catch (err) {
        addChat('sys', 'Mic unavailable (' + err.message + '): text chat still works below.');
      }
    };
    ws.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.type === 'turn.decision') {
        const pill = $('turnDecisionPill');
        if (pill) {
          const act = m.action || 'continue';
          const sc = (m.yield_score || 0).toFixed(2);
          const qms = Math.round(m.queued_ms || 0);
          pill.className = 'pill ' + (act === 'barge_in' ? 'acc' : (act === 'hold' ? 'ok' : ''));
          pill.textContent = `TurnController [${m.style || 'balanced'}]: ${act} (score=${sc}, queued=${qms}ms)`;
        }
      } else if (m.type === 'input_audio_buffer.speech_started') {
        curUserEl = null;
        stopPlayback();
      } else if (m.type === 'input_audio_buffer.speech_stopped' && m.smart_eos) {
        addChat('sys', 'Smart-EOS committed early (~320 ms silence).');
      } else if (m.type === 'conversation.item.input_audio_transcription.delta') {
        if (!curUserEl) curUserEl = addChat('user', '');
        const conf = escHtml(m.confirmed || '');
        const tent = escHtml(m.tentative || '');
        const sep = (conf && tent) ? ' ' : '';
        const revCls = m.revised ? ' rev' : '';
        const revPill = (m.revised && m.prev_tentative)
          ? `<span class="stt-rev-pill">revised: "${escHtml(m.prev_tentative)}" -&gt; "${tent}"</span>`
          : '';
        curUserEl.innerHTML =
          (conf ? `<span class="stt-conf">${conf}</span>` : '') + sep +
          (tent ? `<span class="stt-tent${revCls}">${tent}</span>` : '') + revPill;
        $('chatLog').scrollTop = $('chatLog').scrollHeight;
      } else if (m.type === 'conversation.item.input_audio_transcription.completed') {
        const roleTag = (m.speaker_card && m.speaker_card.relationship) ? ` (${escHtml(m.speaker_card.relationship)})` : '';
        const spk = (m.speaker && m.speaker !== 'unknown') ? `<span class="badge">${escHtml(m.speaker)}${roleTag} · ${Math.round((m.speaker_score || 0) * 100)}%</span>` : '';
        const finalHtml = spk + (m.transcript ? escHtml(m.transcript) : '<em>(empty)</em>');
        if (curUserEl) {
          curUserEl.innerHTML = finalHtml;
          curUserEl = null;
        } else {
          addChat('user', finalHtml);
        }
        $('chatLog').scrollTop = $('chatLog').scrollHeight;
      } else if (m.type === 'response.created') {
        curAsstEl = addChat('asst', '');
        if ($('thinkLaneText')) { $('thinkLaneText').textContent = 'Waiting for reasoning...'; $('thinkLaneBadge').textContent = 'active'; }
        if ($('voiceLaneText')) { $('voiceLaneText').textContent = ''; $('voiceLaneBadge').textContent = 'speaking'; }
      } else if (m.type === 'response.thought.delta') {
        if ($('thinkLaneText')) {
          const prev = $('thinkLaneBadge').textContent === 'thinking' ? $('thinkLaneText').textContent : '';
          $('thinkLaneBadge').textContent = 'thinking';
          $('thinkLaneText').textContent = (prev + (m.delta || '')).slice(-140);
        }
      } else if (m.type === 'response.verdict.held') {
        if ($('thinkLaneBadge')) $('thinkLaneBadge').textContent = 'verdict held';
        addChat('sys', 'Verdict Guard held early guess until reasoning completed.');
      } else if (m.type === 'response.audio_transcript.delta') {
        if (!curAsstEl) curAsstEl = addChat('asst', '');
        curAsstEl.textContent += m.delta || '';
        if ($('voiceLaneText')) {
          $('voiceLaneBadge').textContent = 'speaking';
          $('voiceLaneText').textContent = curAsstEl.textContent.slice(-140);
        }
        $('chatLog').scrollTop = $('chatLog').scrollHeight;
      } else if (m.type === 'response.done') {
        if ($('thinkLaneBadge')) $('thinkLaneBadge').textContent = 'done';
        if ($('voiceLaneBadge')) $('voiceLaneBadge').textContent = 'idle';
      } else if (m.type === 'response.audio.delta' && m.delta) {
        queuePcm24kBase64(m.delta);
      } else if (m.type === 'response.cancelled') {
        stopPlayback();
        if (curAsstEl && typeof m.spoken_text === 'string' && m.truncated) {
          curAsstEl.innerHTML = (m.spoken_text ? escHtml(m.spoken_text) : '<em>(interrupted)</em>') +
            ' <span class="badge">interrupted · ' + Math.round(m.played_ms || 0) + ' ms heard</span>';
        }
        curAsstEl = null;
        addChat('sys', 'Barge-in confirmed: kept heard words only' + (m.played_ms ? ` (${Math.round(m.played_ms)} ms heard).` : '.'));
      } else if (m.type === 'task.started' || m.type === 'task.progress' || m.type === 'task.completed' || m.type === 'task.failed' || m.type === 'task.spoken') {
        const tag = m.type.replace('task.', '');
        const pct = (typeof m.pct === 'number' && m.pct >= 0) ? ` ${m.pct}%` : (typeof m.progress_pct === 'number' && m.progress_pct > 0 ? ` ${m.progress_pct}%` : '');
        addChat('sys', `[Task ${tag}${pct}] ${m.label || m.task_id || ''}${m.text ? ': ' + m.text : ''}`);
      } else if (m.type === 'response.done') {
        curAsstEl = null;
      } else if (m.type === 'error') {
        addChat('sys', 'Error: ' + (m.error && m.error.message));
      }
    };
    ws.onclose = () => {
      if ($('liveMeter')) $('liveMeter').style.width = '0%';
      if ($('turnDecisionPill')) { $('turnDecisionPill').className = 'pill'; $('turnDecisionPill').textContent = 'TurnController: idle (0 MiB VRAM)'; }
      stopLive();
    };
  };
  $('btnWsCancel').onclick = () => { stopPlayback(); if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'response.cancel' })); };
  $('liveText').onkeydown = e => { if (e.key === 'Enter') $('btnLiveSend').click(); };
  $('btnLiveSend').onclick = () => {
    const t = $('liveText').value.trim();
    if (!t || !ws || ws.readyState !== 1) return;
    addChat('user', t);
    ws.send(JSON.stringify({ type: 'conversation.item.create', text: t }));
    ws.send(JSON.stringify({ type: 'response.create', voice: $('liveVoice').value }));
    $('liveText').value = '';
  };

  // TAB 3: TTS STUDIO
)LVUI";
        s += R"LVUI(  document.querySelectorAll('#engChips .chip').forEach(c => c.onclick = () => {
    document.querySelectorAll('#engChips .chip').forEach(x => x.classList.remove('on'));
    c.classList.add('on'); engFilter = c.dataset.eng;
    if (healthData) populateVoices(healthData.voices || [], healthData.default_voice);
  });
  const presets = {
    smith_breeze: ['smith_studio', 'Good evening, Mr. Anderson. (clears throat) All house systems are operating with inevitable precision.', 'Cold, clinical, menacing baritone with deliberate pauses.'],
    breeze_laugh: ['breeze:S0', '(laugh) Everything you are hearing right now is running locally on your own GPU with zero Python.', 'Speak with warm, playful British wit and natural conversational pacing.'],
    breeze_whisper: ['breeze:S0', '(sigh) All house systems are quiet for the night. Should I dim the hallway lights?', 'Speak in a hushed, intimate whisper with soft, calm warmth.'],
    qwen_inst: ['qwen:ryan', 'Attention: the storm system has cleared the ridge and skies are open.', 'Speak with urgent, crisp, excited energy.'],
    en: ['', 'Welcome to llama-voice.cpp. Zero Python, native Vulkan GPU inference, and instant studio voices.', ''],
    prose: ['', 'In 1865, Dr. Smith read the CO2 prefill log on [ecobee](/ˈiːkoʊbiː/|ee-co-bee) at 1080p for $10-$20.', ''],
    fr: ['ff_siwis', 'Bonjour, les tests en français fonctionnent normalement avec notre nouveau moteur local.', ''],
    es: ['ef_dora', 'Hola, buenos días. Todas las pruebas en español funcionan perfectamente en tu computadora.', ''],
    it: ['if_sara', 'Ciao a tutti! Questo è un test vocale completamente locale senza connessione internet.', ''],
    pt: ['pf_dora', 'Olá, bom dia! A síntese de voz em português está funcionando localmente na sua GPU.', '']
  };
  const VD_KEY = 'lv_voice_presets_v1';
  function loadVdPresets() {
    try { return JSON.parse(localStorage.getItem(VD_KEY) || '[]') || []; } catch { return []; }
  }
  function saveVdPresets(arr) {
    try { localStorage.setItem(VD_KEY, JSON.stringify(arr)); } catch {}
  }
  function renderVdPresets() {
    const host = $('vdPresetList');
    if (!host) return;
    host.innerHTML = '';
    const arr = loadVdPresets();
    arr.forEach((p, idx) => {
      const chip = document.createElement('span');
      chip.className = 'chip';
      chip.textContent = p.name + ' ';
      chip.title = (p.voice || 'default') + (p.instruct ? ': ' + p.instruct : '');
      chip.onclick = () => {
        if (p.voice && $('ttsVoice')) $('ttsVoice').value = p.voice;
        if ($('ttsInstruct')) $('ttsInstruct').value = p.instruct || '';
        if ($('ttsRefVoice')) $('ttsRefVoice').value = p.ref_voice || '';
        if ($('ttsCfgRef')) $('ttsCfgRef').value = p.cfg_ref || '';
        if ($('ttsCfgIns')) $('ttsCfgIns').value = p.cfg_ins || '';
        if (p.steps && $('ttsSteps')) { $('ttsSteps').value = p.steps; $('ttsStepsVal').textContent = String(p.steps); }
        if ($('ttsSeed')) $('ttsSeed').value = p.seed || '';
        if (p.text && $('ttsText')) $('ttsText').value = p.text;
        $('ttsStats').textContent = `Loaded preset "${p.name}"`;
      };
      const del = document.createElement('b');
      del.textContent = '×';
      del.style.marginLeft = '4px';
      del.onclick = ev => {
        ev.stopPropagation();
        const cur = loadVdPresets();
        cur.splice(idx, 1);
        saveVdPresets(cur);
        renderVdPresets();
      };
      chip.appendChild(del);
      host.appendChild(chip);
    });
  }
  if ($('btnVdSave')) {
    $('btnVdSave').onclick = () => {
      const nm = $('vdPresetName').value.trim();
      if (!nm) { $('ttsStats').textContent = 'Enter a preset name first'; return; }
      const arr = loadVdPresets().filter(x => x.name !== nm);
      arr.unshift({
        name: nm,
        voice: $('ttsVoice').value,
        instruct: $('ttsInstruct') ? $('ttsInstruct').value.trim() : '',
        ref_voice: $('ttsRefVoice') ? $('ttsRefVoice').value.trim() : '',
        cfg_ref: $('ttsCfgRef') ? $('ttsCfgRef').value.trim() : '',
        cfg_ins: $('ttsCfgIns') ? $('ttsCfgIns').value.trim() : '',
        steps: $('ttsSteps') ? parseInt($('ttsSteps').value, 10) : 12,
        seed: $('ttsSeed') ? $('ttsSeed').value.trim() : '',
        text: $('ttsText').value
      });
      saveVdPresets(arr.slice(0, 24));
      $('vdPresetName').value = '';
      renderVdPresets();
      $('ttsStats').textContent = `Saved preset "${nm}"`;
    };
    renderVdPresets();
  }
  document.querySelectorAll('[data-cue]').forEach(c => c.onclick = () => {
    const ta = $('ttsText');
    const cue = c.dataset.cue;
    const pos = ta.selectionStart || 0;
    const cur = ta.value;
    const sep = (pos > 0 && cur[pos - 1] !== ' ') ? ' ' : '';
    ta.value = cur.slice(0, pos) + sep + cue + ' ' + cur.slice(pos);
    ta.focus();
  });
  document.querySelectorAll('[data-preset]').forEach(c => c.onclick = () => {
    const [v, txt, inst] = presets[c.dataset.preset];
    $('ttsText').value = txt;
    if ($('ttsInstruct')) $('ttsInstruct').value = inst || '';
    if (v && healthData && healthData.voices.some(x => x.name === v)) {
      engFilter = 'all';
      populateVoices(healthData.voices, v);
      $('ttsVoice').value = v;
    }
  });
  $('ttsSpeed').oninput = e => { $('ttsSpeedVal').textContent = parseFloat(e.target.value).toFixed(2); };
  if ($('ttsSteps')) $('ttsSteps').oninput = e => { $('ttsStepsVal').textContent = String(parseInt(e.target.value, 10)); };
  $('btnSynth').onclick = async () => {
    const btn = $('btnSynth'); btn.disabled = true; $('ttsStats').textContent = 'Synthesizing...';
    try {
      const t0 = performance.now();
      const rawFmt = $('ttsFmt').value;
      const payload = {
        input: $('ttsText').value,
        voice: $('ttsVoice').value,
        response_format: (rawFmt === 'wav24' || rawFmt === 'wav32') ? 'wav' : rawFmt,
        speed: parseFloat($('ttsSpeed').value)
      };
      if (rawFmt === 'wav24') payload.wav_format = 'pcm24';
      else if (rawFmt === 'wav32') payload.wav_format = 'f32';
      const stepsVal = $('ttsSteps') ? parseInt($('ttsSteps').value, 10) : NaN;
      const seedStr = $('ttsSeed') ? $('ttsSeed').value.trim() : '';
      if (!isNaN(stepsVal) && stepsVal >= 8 && stepsVal <= 32) payload.steps = stepsVal;
      if (seedStr !== '' && !isNaN(parseInt(seedStr, 10))) payload.seed = parseInt(seedStr, 10);
      const inst = $('ttsInstruct') ? $('ttsInstruct').value.trim() : '';
      const rv = $('ttsRefVoice') ? $('ttsRefVoice').value.trim() : '';
      const cr = $('ttsCfgRef') ? parseFloat($('ttsCfgRef').value) : NaN;
      const ci = $('ttsCfgIns') ? parseFloat($('ttsCfgIns').value) : NaN;
      if (inst) payload.instructions = inst;
      if (rv) payload.ref_voice = rv;
      if (!isNaN(cr) && cr > 0) payload.guidance_scale_ref = cr;
      if (!isNaN(ci) && ci > 0) payload.guidance_scale_ins = ci;
      const resp = await fetch('/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!resp.ok) throw new Error(await resp.text());
      const blob = await resp.blob();
      $('ttsAudio').src = URL.createObjectURL(blob);
      $('ttsAudio').play().catch(() => {});
      const eng = resp.headers.get('X-Engine') || 'tts';
      const ms = resp.headers.get('X-Synth-Ms') || resp.headers.get('X-Synthesis-Ms') || (performance.now() - t0).toFixed(0);
      const sec = resp.headers.get('X-Audio-Seconds') || '?';
      const rtf = resp.headers.get('X-RTF') || '?';
      $('ttsStats').textContent = `${eng} · ${sec}s audio in ${ms} ms (RTF ${rtf})`;
      refreshHealth();
    } catch (e) { $('ttsStats').textContent = 'Error: ' + e.message; }
    btn.disabled = false;
  };

  // Instant Zero-Python Voice Cloning
  async function runClone(blob) {
    const nm = $('cloneName').value.trim();
    if (!nm) { $('cloneStats').textContent = 'Enter a voice name first'; return; }
    $('cloneStats').textContent = 'Cloning voice on GPU...';
    try {
      const fd = new FormData();
      fd.append('name', nm);
      fd.append('file', blob, 'ref.wav');
      const tr = $('cloneTranscript').value.trim();
      if (tr) fd.append('transcript', tr);
      const resp = await fetch('/v1/audio/voices/clone', { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error((data.error && data.error.message) || 'Clone failed');
      $('cloneStats').textContent = `Cloned "${data.name}" (${data.frames} frames, ${Math.round(data.total_ms)} ms${data.auto_transcribed ? ', auto-STT' : ''})`;
      engFilter = 'all';
      document.querySelectorAll('[data-eng]').forEach(x => x.classList.toggle('active', x.dataset.eng === 'all'));
      await refreshHealth();
      if ($('ttsVoice')) $('ttsVoice').value = data.name;
      if ($('liveVoice')) $('liveVoice').value = data.name;
    } catch (e) { $('cloneStats').textContent = 'Error: ' + e.message; }
  }
  $('btnCloneGo').onclick = () => { const f = $('cloneFile').files[0]; if (f) runClone(f); else $('cloneStats').textContent = 'Select a reference audio file'; };
  const cloneMic = createMicRecorder((_, sec) => { $('cloneStats').textContent = `Recording ${sec.toFixed(1)}s...`; });
  $('btnCloneRec').onclick = async () => {
    if (!cloneMic.active) {
      if (!$('cloneName').value.trim()) { $('cloneStats').textContent = 'Enter a voice name first'; return; }
      await cloneMic.start(); $('btnCloneRec').textContent = 'Stop & Clone';
    } else {
      $('btnCloneRec').textContent = 'Record 5s Mic & Clone';
      const wav = await cloneMic.stop();
      await runClone(wav);
    }
  };

  // Custom Pronunciations (/v1/pronunciations)
)LVUI";
        s += R"LVUI(  async function refreshPronunciations() {
    try {
      const r = await fetch('/v1/pronunciations');
      if (!r.ok) return;
      const d = await r.json();
      $('pronCount').textContent = `${d.count || 0} rules` + (d.persisted ? ' (saved)' : ' (in-memory)');
      const host = $('pronList');
      host.innerHTML = '';
      if (!d.rules || !d.rules.length) {
        host.innerHTML = '<span style="font-size:12px;color:var(--mut)">No global rules yet. Add one above or pass --pronunciations-file on startup.</span>';
        return;
      }
      d.rules.forEach(rule => {
        const chip = document.createElement('span');
        chip.className = 'chip';
        const spec = [rule.ipa ? `/${rule.ipa}/` : '', rule.say || ''].filter(Boolean).join(' | ');
        chip.textContent = `${rule.word} = ${spec} ×`;
        chip.title = 'Click to remove rule';
        chip.onclick = async () => {
          await fetch('/v1/pronunciations?word=' + encodeURIComponent(rule.word), { method: 'DELETE' });
          $('pronStats').textContent = `Removed "${rule.word}"`;
          refreshPronunciations();
        };
        host.appendChild(chip);
      });
    } catch {}
  }
  $('btnPronRefresh').onclick = refreshPronunciations;
  $('btnPronAdd').onclick = async () => {
    const word = $('pronWord').value.trim(), ipa = $('pronIpa').value.trim(), say = $('pronSay').value.trim();
    if (!word || (!ipa && !say)) { $('pronStats').textContent = 'Enter a word plus IPA or respelling'; return; }
    try {
      const r = await fetch('/v1/pronunciations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ word, ipa, say })
      });
      if (!r.ok) throw new Error(await r.text());
      $('pronWord').value = ''; $('pronIpa').value = ''; $('pronSay').value = '';
      $('pronStats').textContent = `Saved "${word}"`;
      refreshPronunciations();
    } catch (e) { $('pronStats').textContent = 'Error: ' + e.message; }
  };

  // TAB 4: TRANSCRIBE & DIARIZE
  let lastSttText = '', lastSttFmt = 'txt';
  async function runStt(blob) {
    $('sttStats').textContent = 'Transcribing...';
    const fmt = $('sttFmt').value, lang = $('sttLang').value.trim();
    const diar = $('sttDiar').checked ? '1' : '0';
    const clean = $('sttClean').checked ? '1' : '0';
    const hw = $('sttHotwords').value.trim();
    let q = `response_format=${encodeURIComponent(fmt)}&language=${encodeURIComponent(lang)}&diarize=${diar}&clean=${clean}`;
    if (hw) q += `&hotwords=${encodeURIComponent(hw)}`;
    try {
      const resp = await fetch('/v1/audio/transcriptions?' + q, { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: blob });
      const txt = await resp.text();
      const ms = resp.headers.get('X-Transcribe-Ms') || '?';
      const spk = resp.headers.get('X-Speaker');
      $('sttStats').textContent = `Done in ${ms} ms${spk ? ' · Speaker: ' + spk : ''}`;
      try { lastSttText = JSON.stringify(JSON.parse(txt), null, 2); } catch { lastSttText = txt; }
      lastSttFmt = (fmt === 'srt' || fmt === 'vtt') ? fmt : (fmt === 'text' ? 'txt' : 'json');
      $('sttOut').textContent = lastSttText;
      $('btnSttDl').style.display = lastSttText ? '' : 'none';
      $('btnSttDl').textContent = `Download .${lastSttFmt}`;
      refreshHealth();
    } catch (e) { $('sttStats').textContent = 'Error: ' + e.message; }
  }
  $('btnSttDl').onclick = () => {
    if (!lastSttText) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lastSttText], { type: 'text/plain;charset=utf-8' }));
    a.download = `transcript.${lastSttFmt}`;
    a.click();
  };
  $('btnSttRun').onclick = () => { const f = $('sttFile').files[0]; if (f) runStt(f); };
  const sttMic = createMicRecorder((_, sec) => { $('sttStats').textContent = `Recording ${sec.toFixed(1)}s...`; });
  $('btnSttRec').onclick = async () => {
    if (!sttMic.active) {
      await sttMic.start(); $('btnSttRec').textContent = 'Stop & Transcribe';
    } else {
      $('btnSttRec').textContent = 'Record Mic & Transcribe';
      const wav = await sttMic.stop();
      await runStt(wav);
    }
  };

  // TAB 5: DENOISE, SOFTWARE AEC & SMART-HOME CONTEXT LAB
  $('denBlend').oninput = e => { $('denBlendVal').textContent = parseFloat(e.target.value).toFixed(2); };
  async function runDenoise(blob) {
    $('denStats').textContent = 'Denoising...';
    $('denOrigAudio').src = URL.createObjectURL(blob);
    const blend = parseFloat($('denBlend').value).toFixed(2);
    const attn = $('denAttn').value;
    const nat = $('denNatural').checked ? '1' : '0';
    const q = `blend=${encodeURIComponent(blend)}&natural=${nat}` + (attn ? `&attn_limit_db=${encodeURIComponent(attn)}` : '');
    try {
      const t0 = performance.now();
      const resp = await fetch('/v1/audio/denoise?' + q, { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: blob });
      if (!resp.ok) throw new Error(await resp.text());
      const outBlob = await resp.blob();
      $('denCleanAudio').src = URL.createObjectURL(outBlob);
      const ms = resp.headers.get('X-Denoise-Ms') || (performance.now() - t0).toFixed(1);
      const eng = resp.headers.get('X-Engine') || 'dpdfnet';
      $('denStats').textContent = `${eng} · done in ${ms} ms`;
    } catch (e) { $('denStats').textContent = 'Error: ' + e.message; }
  }
  $('btnDenRun').onclick = () => { const f = $('denFile').files[0]; if (f) runDenoise(f); };
  const denMic = createMicRecorder((_, sec) => { $('denStats').textContent = `Recording ${sec.toFixed(1)}s...`; });
  $('btnDenRec').onclick = async () => {
    if (!denMic.active) {
      await denMic.start(); $('btnDenRec').textContent = 'Stop & Denoise';
    } else {
      $('btnDenRec').textContent = 'Record Mic & Denoise';
      const wav = await denMic.stop();
      await runDenoise(wav);
    }
  };
  $('btnAecRun').onclick = async () => {
    const fm = $('aecMicFile').files[0], fr = $('aecRefFile').files[0];
    if (!fm || !fr) { $('aecStats').textContent = 'Select both mic & ref files'; return; }
    $('aecStats').textContent = 'Cancelling echo...';
    try {
      const fd = new FormData();
      fd.append('mic', fm);
      fd.append('ref', fr);
      const q = $('aecCascade').checked ? '?denoise=1' : '';
      const t0 = performance.now();
      const resp = await fetch('/v1/audio/aec' + q, { method: 'POST', body: fd });
      if (!resp.ok) throw new Error(await resp.text());
      const outBlob = await resp.blob();
      $('aecOutAudio').src = URL.createObjectURL(outBlob);
      const ms = (performance.now() - t0).toFixed(1);
      const erle = resp.headers.get('X-AEC-ERLE-dB');
      $('aecStats').textContent = `Done in ${ms} ms` + (erle ? ` · ERLE ${erle} dB` : '');
    } catch (e) { $('aecStats').textContent = 'Error: ' + e.message; }
  };
  async function refreshVoiceContext() {
    try {
      const r = await fetch('/v1/voice/context');
      if (r.ok) {
        const d = await r.json();
        $('ctxOut').textContent = JSON.stringify(d, null, 2);
      }
    } catch {}
    try {
      const r2 = await fetch('/v1/wake/events?limit=15');
      if (r2.ok) {
        const d2 = await r2.json();
        let hdr = '';
        try {
          const r3 = await fetch('/v1/aec/status');
          if (r3.ok) {
            const a = await r3.json();
            const aecTxt = a.aec_enabled
              ? `AEC${a.post_filter?'+RES':''}: ${a.delay_locked ? 'LOCKED' : 'auto'} delay=${(a.detected_delay_ms||0).toFixed(0)}ms ERLE=${(a.erle_recent_db||a.erle_db||0).toFixed(1)}dB`
              : 'AEC: off';
            const fuTxt = a.followup_s > 0
              ? ` | Follow-Up (${a.followup_s}s): ${a.followup_triggers||0} trig / ${a.followup_chatter_drops||0} dropped${a.followup_active ? ' [LISTENING]' : ''}`
              : '';
            hdr += aecTxt + fuTxt + '\n';
          }
        } catch {}
        if (d2.nearmiss_checked || d2.nearmiss_rescued || d2.vad_spotter_checked || d2.vad_spotter_rescued) {
          hdr += `Rescue: NM ${d2.nearmiss_rescued||0}/${d2.nearmiss_checked||0} | VAD-Spotter ${d2.vad_spotter_rescued||0}/${d2.vad_spotter_checked||0}\n`;
        }
        if (!d2.events || !d2.events.length) {
          $('wakeEvOut').textContent = hdr + 'No wake events recorded yet.';
        } else {
          $('wakeEvOut').textContent = hdr + d2.events.map(ev => {
            const st = ev.detected ? (ev.nearmiss ? 'RESCUE' : 'HIT') : 'REJ';
            const src = ev.filtered ? 'DPDFNet' : 'RAW';
            const pk = typeof ev.peak === 'number' ? ev.peak.toFixed(2) : '?';
            const spk = ev.speaker ? ` spk=${ev.speaker}(${(ev.owner_cos||0).toFixed(2)})` : '';
            const sc = ev.self_cos ? ` self=${ev.self_cos.toFixed(2)}` : '';
            const rsn = ev.reason ? ` [${ev.reason}]` : '';
            const llr = (typeof ev.llr_avg === 'number' && ev.llr_avg > -90) ? ` llr=${ev.llr_avg.toFixed(1)}` : '';
            const txt = ev.wake_stt ? ` "${ev.wake_stt}"` : '';
            return `${ev.time || ''} ${st} ${src} peak=${pk}${spk}${sc}${rsn}${llr}${txt}`;
          }).join('\n');
        }
      }
    } catch {}
  }
  $('btnCtxRefresh').onclick = refreshVoiceContext;

)LVUI";
        s += R"LVUI(  // Engine #18 Nemotron-3-Diarization & Engine #19 VoxLock UI handlers
  if ($('btnDiarRun')) $('btnDiarRun').onclick = async () => {
    const f = ($('diarFile').files[0]) || ($('sttFile').files[0]);
    if (!f) { $('diarStats').textContent = 'Select a meeting audio file first'; return; }
    $('diarStats').textContent = 'Diarizing...';
    try {
      const mode = $('diarMode').value, fmt = $('diarFmt').value;
      const t0 = performance.now();
      const resp = await fetch(`/v1/audio/diarize?mode=${encodeURIComponent(mode)}&format=${encodeURIComponent(fmt)}`, {
        method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: f
      });
      const txt = await resp.text();
      if (!resp.ok) throw new Error(txt);
      const ms = (performance.now() - t0).toFixed(0);
      $('diarStats').textContent = `Done in ${ms} ms (${mode})`;
      try { $('diarOut').textContent = JSON.stringify(JSON.parse(txt), null, 2); } catch { $('diarOut').textContent = txt; }
    } catch (e) { $('diarStats').textContent = 'Error: ' + e.message; }
  };

  if ($('btnVlEnroll')) $('btnVlEnroll').onclick = async () => {
    const f = $('vlRefFile').files[0];
    const spk = ($('vlSpeaker').value.trim()) || 'target';
    if (!f) { $('vlEnrollStats').textContent = 'Select a 3-10 s reference voice file'; return; }
    $('vlEnrollStats').textContent = 'Enrolling target...';
    try {
      const resp = await fetch(`/v1/audio/isolate/enroll?speaker=${encodeURIComponent(spk)}`, {
        method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: f
      });
      const txt = await resp.text();
      if (!resp.ok) throw new Error(txt);
      const d = JSON.parse(txt);
      $('vlEnrollStats').className = 'pill ok';
      $('vlEnrollStats').textContent = `Enrolled "${d.speaker || spk}" (${(d.enroll_ms || 0).toFixed(1)} ms)`;
    } catch (e) { $('vlEnrollStats').textContent = 'Error: ' + e.message; }
  };

  if ($('btnVlRun')) $('btnVlRun').onclick = async () => {
    const f = $('vlMixFile').files[0];
    const spk = ($('vlSpeaker').value.trim()) || 'target';
    if (!f) { $('vlStats').textContent = 'Select a mixed audio file first'; return; }
    $('vlStats').textContent = 'Isolating target speaker...';
    try {
      const t0 = performance.now();
      const resp = await fetch(`/v1/audio/isolate?speaker=${encodeURIComponent(spk)}`, {
        method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: f
      });
      if (!resp.ok) throw new Error(await resp.text());
      const blob = await resp.blob();
      $('vlOutAudio').src = URL.createObjectURL(blob);
      const ms = resp.headers.get('X-Isolate-Ms') || (performance.now() - t0).toFixed(1);
      $('vlStats').textContent = `Isolated "${spk}" in ${ms} ms (0 MiB VRAM)`;
    } catch (e) { $('vlStats').textContent = 'Error: ' + e.message; }
  };

  // Live Wake & Wyoming ASR Diagnostics (/v1/wake/recent + /v1/wake/stats)
  let wakeKindFilter = '';
  document.querySelectorAll('[data-wkind]').forEach(c => c.onclick = () => {
    document.querySelectorAll('[data-wkind]').forEach(x => x.classList.remove('on'));
    c.classList.add('on');
    wakeKindFilter = c.dataset.wkind || '';
    refreshWakeRecent();
  });
  async function refreshWakeRecent() {
    try {
      const [rStats, rRec] = await Promise.all([
        fetch('/v1/wake/stats'),
        fetch('/v1/wake/recent?limit=32' + (wakeKindFilter ? '&kind=' + encodeURIComponent(wakeKindFilter) : ''))
      ]);
      if (rStats.ok) {
        const s = await rStats.json();
        const phrases = (s.custom_phrases && s.custom_phrases.length) ? s.custom_phrases.join(', ') : 'default';
        $('wakeStatsPills').innerHTML = [
          `<span class="pill ok">Wake Hits <b>${s.wake_hits || 0}</b> (rej ${s.wake_rejects || 0})</span>`,
          `<span class="pill">One-Breath <b>${s.one_breath_handoffs || 0}</b></span>`,
          `<span class="pill">ASR Turns <b>${s.asr_turns || 0}</b> (empty ${s.asr_empty || 0}, timeout ${s.asr_timeouts || 0})</span>`,
          `<span class="pill">Avg ASR <b>${(s.asr_avg_total_ms || 0).toFixed(0)} ms</b></span>`,
          `<span class="pill ${s.asr_voxlock_wins ? 'ok' : ''}">VoxLock <b>${escHtml(s.wake_voxlock_mode || 'off')}</b> (${s.asr_voxlock_wins || 0}/${s.asr_voxlock_runs || 0} wins)</span>`,
          `<span class="pill">Phrases: <b>${escHtml(phrases)}</b></span>`
        ].join('');
      }
      if (rRec.ok) {
        const d = await rRec.json();
        if (!d.turns || !d.turns.length) {
          $('wakeRecentOut').textContent = 'No wake or Wyoming ASR turns recorded yet.';
        } else {
          $('wakeRecentOut').textContent = d.turns.map(t => {
            if (t.kind === 'wake') {
              const st = t.accepted ? 'WAKE-HIT' : 'WAKE-REJ';
              const ho = t.handoff_ms ? ` handoff=${t.handoff_ms}ms(cmd=${t.has_cmd ? 1 : 0})` : '';
              const spk = t.speaker ? ` spk=${t.speaker}(${(t.speaker_cos || 0).toFixed(2)})` : '';
              const stt = t.wake_stt ? ` "${t.wake_stt}"` : '';
              return `#${t.id} ${t.time} ${st} [${t.source}] ${t.model} pk=${(t.peak || 0).toFixed(2)}${ho}${spk} (${t.reason || ''})${stt}`;
            }
            const ho = t.handoff_ms ? ` pre=${t.handoff_ms}ms(cmd=${t.has_cmd ? 1 : 0})` : '';
            const vl = t.voxlock ? ` ${t.voxlock}` : '';
            const spk = t.speaker ? ` spk=${t.speaker}(${(t.speaker_cos || 0).toFixed(2)})` : '';
            return `#${t.id} ${t.time} ASR ${(t.audio_s || 0).toFixed(2)}s in ${(t.total_ms || 0).toFixed(0)}ms eos=${t.eos_reason || '-'} lp=${(t.avg_logprob || 0).toFixed(2)} snr=${(t.snr_db || 0).toFixed(1)}dB${ho}${spk}${vl} -> "${t.transcript || ''}"`;
          }).join('\n');
        }
      }
    } catch {}
  }
  if ($('btnRecentRefresh')) $('btnRecentRefresh').onclick = refreshWakeRecent;

  refreshHealth(); refreshSpeakers(); refreshVoiceContext(); refreshWakeRecent(); refreshPronunciations();
)LVUI";
        s += R"LVUI(
  let activeMemSpeaker = '';
  async function refreshGuests() {
    try {
      const r = await fetch('/v1/audio/speakers/guests');
      if (!r.ok) return;
      const d = await r.json();
      const gs = d.guests || [];
      const sec = $('guestSection');
      if (!sec) return;
      if (!gs.length) { sec.style.display = 'none'; return; }
      sec.style.display = '';
      $('guestList').innerHTML = gs.map(g => {
        const qg = g.id.replace(/'/g, "\\'");
        const snip = g.last_transcript ? `<div class="spk-meta">"${escHtml(g.last_transcript)}"</div>` : '';
        const rm = g.last_room ? ` · ${escHtml(g.last_room)}` : '';
        return `<div class="spk-item"><div><div class="spk-name">${escHtml(g.id)} <span class="badge">${g.sample_count} turns</span></div><div class="spk-meta">${g.exemplars} voice clips${rm}</div>${snip}</div><div class="row fit"><button class="btn fit" onclick="window._claimGuest('${qg}')">Claim / Merge</button><button class="danger fit" onclick="window._delGuest('${qg}')">Dismiss</button></div></div>`;
      }).join('');
    } catch {}
  }
  window._claimGuest = async gid => {
    const target = prompt(`Assign ${gid} to a member name (enter a new name to create a profile, or an existing name to merge):`, '');
    if (!target || !target.trim()) return;
    const rel = prompt(`Optional relationship for ${target.trim()} (e.g. family, guest, partner):`, '');
    const body = { guest_id: gid, target: target.trim(), merge: true };
    if (rel && rel.trim()) body.relationship = rel.trim();
    const res = await fetch('/v1/audio/speakers/bind', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (res.ok) { refreshSpeakers(); refreshGuests(); refreshHealth(); }
  };
  window._delGuest = async gid => {
    await fetch('/v1/audio/speakers/guests?id=' + encodeURIComponent(gid), { method: 'DELETE' });
    refreshGuests(); refreshHealth();
  };
  window._viewMemory = async name => {
    activeMemSpeaker = name;
    const panel = $('memPanel');
    if (!panel) return;
    panel.style.display = '';
    $('memTitle').textContent = `Speaker Memory: ${name}`;
    try {
      const d = await (await fetch('/v1/audio/speakers/memory?speaker=' + encodeURIComponent(name))).json();
      const facts = (d.facts || []).map(f => {
        const qf = f.id.replace(/'/g, "\\'");
        return `<div class="row" style="justify-content:space-between;padding:4px 0"><span><b>[${escHtml(f.category)}]</b> ${escHtml(f.text)}</span><button class="sec fit" onclick="window._delMemoryFact('${qf}')">x</button></div>`;
      }).join('');
      const eps = (d.episodes || []).slice(-6).reverse().map(e => `<div class="spk-meta">• ${escHtml(e.text)}</div>`).join('');
      $('memBody').innerHTML = (facts || '<div class="note">No pinned facts yet.</div>') + (eps ? `<div style="margin-top:8px"><b>Recent verified turns:</b>${eps}</div>` : '');
    } catch { $('memBody').textContent = 'Failed to load speaker memory.'; }
  };
  window._delMemoryFact = async fid => {
    if (!activeMemSpeaker) return;
    await fetch(`/v1/audio/speakers/memory?speaker=${encodeURIComponent(activeMemSpeaker)}&fact_id=${encodeURIComponent(fid)}`, { method: 'DELETE' });
    window._viewMemory(activeMemSpeaker);
  };
  if ($('btnAddFact')) $('btnAddFact').onclick = async () => {
    if (!activeMemSpeaker) return;
    const txt = prompt(`Pin a remembered fact or preference for ${activeMemSpeaker}:`, '');
    if (!txt || !txt.trim()) return;
    await fetch('/v1/audio/speakers/memory', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speaker: activeMemSpeaker, kind: 'fact', text: txt.trim(), explicit: true })
    });
    window._viewMemory(activeMemSpeaker);
  };
  if ($('btnClearMem')) $('btnClearMem').onclick = async () => {
    if (!activeMemSpeaker || !confirm(`Clear all stored local memory for ${activeMemSpeaker}?`)) return;
    await fetch('/v1/audio/speakers/memory?speaker=' + encodeURIComponent(activeMemSpeaker), { method: 'DELETE' });
    window._viewMemory(activeMemSpeaker);
  };
  if ($('btnCloseMem')) $('btnCloseMem').onclick = () => { $('memPanel').style.display = 'none'; activeMemSpeaker = ''; };
  refreshGuests();
  setInterval(() => { refreshHealth(); if ($('tab-lab').classList.contains('active')) { refreshVoiceContext(); refreshWakeRecent(); } if ($('tab-people') && $('tab-people').classList.contains('active')) { refreshGuests(); } }, 4000);
)LVUI";
        s += R"LVUI(
  // ===== Live Diarize: WS /v1/audio/diarize/stream (mic + file streaming, speaker cards) =====
  const LD_COL = ['#ffb020', '#22d3ee', '#a3e635', '#a78bfa', '#ff7a6b', '#38bdf8', '#fb7185', '#2dd4bf'];
  const LD_FRAME = 1600;
  const LD = { ws: null, run: false, stopping: false, mode: '', state: 'Stopped', segs: new Map(), cards: new Map(), roster: {}, seen: new Set(), lanes: [], frames: [], tlEnd: 0, audioS: 0, sent: 0, lag: 0, buf: new Int16Array(0), rs: null, ctx: null, stream: null, proc: null, hl: -1, lock: false, cut: 0, done: false, stopT: 0, tick: 0, raf: 0 };
  const ldCol = s => LD_COL[((s % 8) + 8) % 8];
  const ldPad = n => String(n).padStart(2, '0');
  const ldClockMs = ms => { const s = Math.max(0, Math.floor(ms / 1000)); return ldPad(Math.floor(s / 60)) + ':' + ldPad(s % 60); };
  const ldSleep = ms => new Promise(r => setTimeout(r, ms));
  const ldSlot = o => { const v = o.speaker_slot !== undefined ? o.speaker_slot : o.slot; const n = Number(v); return Number.isFinite(n) ? (n | 0) : 0; };
  const ldKey = s => (s.segment_id !== undefined ? s.segment_id : (s.id !== undefined ? s.id : ldSlot(s) + ':' + s.start_ms));
  function ldName(slot, seg) {
    const r = LD.roster[slot];
    const n = (r && (r.display_name || r.label)) || (seg && (seg.display_name || seg.speaker_label));
    return n || ('Speaker ' + (slot + 1));
  }
  function ldIsGuest(slot, seg) {
    const r = LD.roster[slot];
    if (r && r.is_guest !== undefined) return !!r.is_guest;
    return !!(seg && seg.is_guest);
  }
  function ldRoster(o) {
    if (!o) return false;
    const slot = ldSlot(o);
    const prev = LD.roster[slot] || {};
    const key = p => (p.display_name || '') + '|' + (p.label || '') + '|' + !!p.is_guest;
    const next = Object.assign({}, prev, o, { slot });
    if (!next.display_name && prev.display_name) next.display_name = prev.display_name;
    LD.roster[slot] = next;
    LD.seen.add(slot);
    return key(prev) !== key(next);
  }
  function ldNote(msg) { $('ldNote').textContent = msg || ''; }
  function ldPills() {
    const st = $('ldState');
    st.textContent = LD.state;
    st.className = 'pill' + ({ Live: ' ok', Connecting: ' acc', Finalizing: ' acc', Error: ' ld-err' }[LD.state] || '');
    $('ldClock').innerHTML = 'Audio <b>' + ldClockMs(Math.max(LD.sent / 16, LD.audioS * 1000)) + '</b>';
    $('ldNspk').innerHTML = '<b>' + LD.seen.size + '</b> speaker' + (LD.seen.size === 1 ? '' : 's');
    $('ldLag').innerHTML = 'Latency <b>' + (LD.lag > 0 ? Math.round(LD.lag) + ' ms' : '--') + '</b>';
  }
  function ldUi() {
    const m = $('ldMic'), f = $('ldFileBtn');
    m.textContent = LD.run && LD.mode === 'mic' ? 'Stop' : 'Start Mic Stream';
    f.textContent = LD.run && LD.mode === 'file' ? 'Stop' : 'Stream WAV File';
    m.classList.toggle('ld-stop', LD.run && LD.mode === 'mic');
    f.classList.toggle('ld-stop', LD.run && LD.mode === 'file');
    m.disabled = LD.run && LD.mode === 'file';
    f.disabled = LD.run && LD.mode === 'mic';
  }
  function ldSetState(s) { LD.state = s; ldPills(); }
  function ldEmpty() { $('ldEmpty').style.display = LD.cards.size ? 'none' : ''; }
  function ldPaint(el, seg) {
    const slot = ldSlot(seg);
    el.dataset.slot = slot;
    el.style.setProperty('--c', ldCol(slot));
    el.querySelector('.ld-nm').textContent = ldName(slot, seg);
    el.querySelector('.ld-guest').hidden = !ldIsGuest(slot, seg);
    el.querySelector('.ld-ov').hidden = !seg.is_overlap;
    el.querySelector('.ld-time').textContent = ldClockMs(seg.start_ms || 0) + ' - ' + ldClockMs(seg.end_ms || 0);
    const t = el.querySelector('.ld-txt');
    if (t.textContent !== (seg.text || '')) t.textContent = seg.text || '';
    el.classList.toggle('live', seg.is_final === false);
    el.classList.toggle('hl', LD.hl === slot);
  }
  function ldMakeCard(seg, key) {
    const el = document.createElement('div');
    el.className = 'ld-card';
    el._id = key;
    el.innerHTML = '<div class="ld-top"><span class="ld-badge"><i></i><span class="ld-nm"></span></span><span class="ld-guest">Guest</span><span class="ld-ov">Overlap</span><button class="ld-ren" title="Rename or claim this speaker">Rename</button><span class="ld-time"></span></div><div class="ld-txt"></div>';
    el.querySelector('.ld-ren').onclick = () => ldRename(ldSlot(LD.segs.get(key) || seg));
    return el;
  }
  function ldUpsert(list) {
    const feed = $('ldFeed');
    const near = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 80;
    for (const s of list || []) {
      if (!s || (LD.cut && (s.end_ms || 0) <= LD.cut)) continue;
      const k = ldKey(s);
      LD.segs.set(k, s);
      LD.seen.add(ldSlot(s));
      let el = LD.cards.get(k);
      if (!el) {
        el = ldMakeCard(s, k);
        LD.cards.set(k, el);
        let before = null;
        const kids = feed.children;
        for (let i = kids.length - 1; i >= 0; i--) {
          const c = kids[i];
          if (!c._id && c._id !== 0) continue;
          const o = LD.segs.get(c._id);
          if (o && o.start_ms <= s.start_ms) break;
          before = c;
        }
        feed.insertBefore(el, before);
      }
      ldPaint(el, s);
    }
    ldEmpty();
    if (near) feed.scrollTop = feed.scrollHeight;
  }
  function ldRepaintAll() {
    for (const [k, el] of LD.cards) { const s = LD.segs.get(k); if (s) ldPaint(el, s); }
    ldPills(); ldDraw();
  }
  function ldSetHl(slot, lock) {
    LD.hl = slot;
    $('ldFeed').classList.toggle('hl', slot >= 0);
    for (const el of LD.cards.values()) el.classList.toggle('hl', Number(el.dataset.slot) === slot);
    if (lock !== undefined) LD.lock = lock;
    ldDraw();
  }
  async function ldRename(slot) {
    const r = LD.roster[slot] || {};
    const cur = ldName(slot);
    const gid = r.is_guest && /^guest_/i.test(r.label || '') ? r.label : '';
    const init = (gid || /^Speaker \d+$/.test(cur)) ? '' : cur;
    const name = prompt(gid ? `Claim ${gid} as (member name):` : `Name for ${cur}:`, init);
    if (!name || !name.trim()) return;
    const nm = name.trim();
    ldRoster({ slot, display_name: nm, is_guest: false });
    if (LD.ws && LD.ws.readyState === 1) {
      const msg = { type: 'speaker.rename', speaker_slot: slot, name: nm };
      if (gid) msg.guest_id = gid;
      LD.ws.send(JSON.stringify(msg));
    } else if (gid) {
      try { await fetch('/v1/audio/speakers/bind', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ guest_id: gid, target: nm, merge: true }) }); } catch {}
    }
    ldRepaintAll();
  }
  function ldTimeline(m) {
    for (const f of m.frames || []) {
      const t = f.t !== undefined ? f.t : f.time_ms;
      if (t === undefined || (LD.cut && t < LD.cut)) continue;
      const p = Array.isArray(f.p) ? f.p : (Array.isArray(f.probs) ? f.probs : null);
      let mask = f.mask === undefined || f.mask === null ? null : (f.mask | 0);
      if (mask === null) { mask = 0; if (p) for (let b = 0; b < 8; b++) if ((p[b] || 0) > 0.45) mask |= 1 << b; }
      const o = { t, mask, p };
      const n = LD.frames.length;
      if (!n || t > LD.frames[n - 1].t) LD.frames.push(o);
      else for (let i = n - 1; i >= 0 && i >= n - 64; i--) if (LD.frames[i].t === t) { LD.frames[i] = o; break; }
      for (let b = 0; b < 8; b++) if ((mask >> b) & 1) LD.seen.add(b);
      if (t > LD.tlEnd) LD.tlEnd = t;
    }
    if (LD.frames.length > 40000) LD.frames.splice(0, 8000);
    ldPills(); ldDraw();
  }
  function ldOnMsg(ev) {
    if (typeof ev.data !== 'string') return;
    let m; try { m = JSON.parse(ev.data); } catch { return; }
    switch (m.type) {
      case 'session.ready':
        if (LD.state === 'Connecting') ldSetState('Live');
        break;
      case 'diarize.timeline': ldTimeline(m); break;
      case 'diarize.delta': {
        let ch = false;
        for (const o of m.speakers || []) if (ldRoster(o)) ch = true;
        ldUpsert(m.segments);
        if (m.audio_s !== undefined) { LD.audioS = m.audio_s; LD.lag = Math.max(0, LD.sent / 16 - m.audio_s * 1000); }
        else if (m.compute_ms !== undefined) LD.lag = m.compute_ms;
        if (ch) ldRepaintAll(); else { ldPills(); ldDraw(); }
        break;
      }
      case 'diarize.speaker':
        ldRoster({ slot: m.speaker_slot, label: m.label, display_name: m.display_name, is_guest: m.is_guest, score: m.score });
        ldRepaintAll();
        break;
      case 'diarize.done':
        for (const o of m.speakers || []) ldRoster(o);
        ldUpsert(m.segments);
        LD.segs.forEach(s => { s.is_final = true; });
        if (m.audio_s !== undefined) LD.audioS = m.audio_s;
        LD.done = true;
        ldRepaintAll();
        ldFinish('Stopped');
        break;
      case 'error':
        ldNote(m.message || 'Server error');
        if (m.fatal) ldFinish('Error', m.message || 'Server error');
        break;
    }
  }
)LVUI";
        s += R"LVUI(  function ldDraw() { if (!LD.raf) LD.raf = requestAnimationFrame(ldPaintTl); }
  function ldPaintTl() {
    LD.raf = 0;
    const cv = $('ldCanvas'), W = cv.clientWidth;
    if (!W) return;
    const lanes = [...LD.seen].sort((a, b) => a - b);
    LD.lanes = lanes;
    const LH = 30, TOP = 10, BOT = 22, GUT = 128, RP = 8;
    const H = TOP + Math.max(2, lanes.length) * LH + BOT;
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.height = H + 'px'; }
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#0b0c11'; g.fillRect(0, 0, W, H);
    const win = $('ldWin').value;
    const t1 = Math.max(LD.tlEnd, 1000);
    const span = win === 'full' ? Math.max(t1, 5000) : Number(win) * 1000;
    const t0 = t1 - span, pw = W - GUT - RP;
    const X = t => GUT + (t - t0) / span * pw;
    g.font = '11px ui-monospace,monospace'; g.textBaseline = 'middle';
    lanes.forEach((s, i) => {
      const y = TOP + i * LH;
      g.fillStyle = LD.hl === s ? 'rgba(255,255,255,.09)' : (i % 2 ? 'rgba(255,255,255,.015)' : 'rgba(255,255,255,.035)');
      g.fillRect(0, y, W, LH);
      g.fillStyle = ldCol(s); g.beginPath(); g.arc(14, y + LH / 2, 4, 0, 6.2832); g.fill();
      g.fillStyle = LD.hl === s || LD.hl < 0 ? '#eceef4' : '#8f95ab';
      let nm = ldName(s); if (nm.length > 15) nm = nm.slice(0, 14) + '..';
      g.fillText(nm, 26, y + LH / 2);
    });
    let tick = 60;
    for (const c of [1, 2, 5, 10, 15, 30, 60, 120, 300, 600]) { if (span / 1000 / c <= pw / 70) { tick = c; break; } }
    g.strokeStyle = 'rgba(255,255,255,.07)'; g.fillStyle = '#8f95ab'; g.textAlign = 'center'; g.lineWidth = 1;
    for (let t = Math.ceil(Math.max(0, t0) / 1000 / tick) * tick; t * 1000 <= t1; t += tick) {
      const x = Math.round(X(t * 1000)) + .5;
      g.beginPath(); g.moveTo(x, TOP); g.lineTo(x, H - BOT); g.stroke();
      g.fillText(ldClockMs(t * 1000), x, H - 9);
    }
    g.textAlign = 'left';
    const fr = LD.frames;
    let lo = 0, hi = fr.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (fr[mid].t < t0 - 2000) lo = mid + 1; else hi = mid; }
    const step = fr.length > 1 ? Math.min(400, Math.max(20, fr[fr.length - 1].t - fr[fr.length - 2].t)) : 80;
    const bars = (act, y, h, col) => {
      let rs = null, re = 0;
      const flush = () => { if (rs !== null) { const xa = Math.max(GUT, X(rs)), xb = Math.min(GUT + pw, X(re)); if (xb > xa) { g.fillStyle = col; g.fillRect(xa, y, Math.max(1.5, xb - xa), h); } rs = null; } };
      for (let i = lo; i < fr.length; i++) {
        const f = fr[i];
        if (f.t > t1) break;
        if (act(f)) {
          if (rs !== null && f.t - re > step * 1.6) flush();
          if (rs === null) rs = f.t;
          re = f.t + (i + 1 < fr.length ? Math.min(fr[i + 1].t - f.t, step * 2) : step);
        } else flush();
      }
      flush();
    };
    lanes.forEach((s, i) => bars(f => (f.mask >> s) & 1, TOP + i * LH + 5, LH - 10, ldCol(s)));
    bars(f => (f.mask & (f.mask - 1)) !== 0, 2, 3, '#ff7a6b');
    if (!lanes.length) { g.fillStyle = '#8f95ab'; g.textAlign = 'center'; g.fillText('Speaker lanes appear when speech is detected', W / 2, TOP + LH); g.textAlign = 'left'; }
    const px = W - RP;
    g.save(); g.shadowColor = '#ff9a3c'; g.shadowBlur = 8; g.fillStyle = '#ffffff'; g.fillRect(px - 1, 0, 2, H - BOT + 4); g.restore();
  }
  function ldLaneAt(ev) {
    const cv = $('ldCanvas'), r = cv.getBoundingClientRect();
    const i = Math.floor((ev.clientY - r.top - 10) / 30);
    return i >= 0 && i < LD.lanes.length ? LD.lanes[i] : -1;
  }
  $('ldCanvas').onmousemove = ev => { if (!LD.lock) { const s = ldLaneAt(ev); if (s !== LD.hl) ldSetHl(s); } };
  $('ldCanvas').onmouseleave = () => { if (!LD.lock && LD.hl >= 0) ldSetHl(-1); };
  $('ldCanvas').onclick = ev => {
    const s = ldLaneAt(ev);
    if (s < 0 || (LD.lock && LD.hl === s)) { ldSetHl(-1, false); return; }
    ldSetHl(s, true);
    for (const el of LD.cards.values()) if (Number(el.dataset.slot) === s) { el.scrollIntoView({ block: 'nearest' }); break; }
  };
  $('ldWin').onchange = ldDraw;
  window.addEventListener('resize', ldDraw);
  document.querySelector('.tab[data-tab="diar"]').addEventListener('click', () => setTimeout(ldDraw, 0));

  // ---- audio capture / streaming ----
  const ldToI16 = f => { const o = new Int16Array(f.length); for (let i = 0; i < f.length; i++) { const v = Math.max(-1, Math.min(1, f[i])); o[i] = v < 0 ? v * 32768 : v * 32767; } return o; };
  function ldResampler(inRate) {
    const step = inRate / 16000, w = Math.max(1, Math.round(step));
    let carry = new Float32Array(0), pos = 0;
    return x => {
      const a = new Float32Array(carry.length + x.length);
      a.set(carry); a.set(x, carry.length);
      const out = [];
      while (pos + w + 1 < a.length) {
        const i = Math.floor(pos);
        let s = 0;
        if (step >= 1.5) { for (let k = 0; k < w; k++) s += a[i + k]; s /= w; }
        else { const fr = pos - i; s = a[i] * (1 - fr) + a[i + 1] * fr; }
        out.push(s);
        pos += step;
      }
      const d = Math.floor(pos);
      carry = a.slice(d); pos -= d;
      return Float32Array.from(out);
    };
  }
  function ldSendPcm(i16) { if (LD.ws && LD.ws.readyState === 1 && i16.length) LD.ws.send(i16); }
  function ldPushI16(x) {
    const b = new Int16Array(LD.buf.length + x.length);
    b.set(LD.buf); b.set(x, LD.buf.length);
    let o = 0;
    while (b.length - o >= LD_FRAME) { ldSendPcm(b.slice(o, o + LD_FRAME)); LD.sent += LD_FRAME; o += LD_FRAME; }
    LD.buf = b.slice(o);
  }
  function ldCleanupAudio() {
    try { if (LD.stream) LD.stream.getTracks().forEach(t => t.stop()); } catch {}
    try { if (LD.proc) { LD.proc.onaudioprocess = null; LD.proc.disconnect(); } } catch {}
    try { if (LD.ctx) LD.ctx.close(); } catch {}
    LD.stream = null; LD.proc = null; LD.ctx = null; LD.rs = null;
  }
  function ldFinish(state, msg) {
    clearTimeout(LD.stopT); clearInterval(LD.tick);
    ldCleanupAudio();
    LD.run = false; LD.stopping = false; LD.mode = '';
    const ws = LD.ws; LD.ws = null;
    if (ws) { try { ws.close(); } catch {} }
    ldNote(msg || '');
    ldSetState(state); ldUi(); ldDraw();
  }
  function ldReset() {
    for (const el of LD.cards.values()) el.remove();
    LD.segs.clear(); LD.cards.clear(); LD.roster = {}; LD.seen.clear(); LD.frames = []; LD.lanes = [];
    LD.tlEnd = 0; LD.audioS = 0; LD.sent = 0; LD.lag = 0; LD.cut = 0; LD.done = false; LD.buf = new Int16Array(0);
    ldSetHl(-1, false); ldEmpty(); ldPills(); ldDraw();
  }
  function ldBegin(mode) {
    ldReset(); ldNote('');
    LD.run = true; LD.stopping = false; LD.mode = mode;
    ldSetState('Connecting'); ldUi();
    clearInterval(LD.tick);
    LD.tick = setInterval(() => { ldPills(); ldDraw(); }, 250);
  }
  function ldOpen() {
    return new Promise((res, rej) => {
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const cfg = { language: $('ldLang').value, latency: $('ldLatSel').value, denoise: $('ldDenoise').checked, auto_guest: $('ldGuest').checked };
      const q = new URLSearchParams({ lang: cfg.language, latency: cfg.latency, denoise: cfg.denoise ? '1' : '0', auto_guest: cfg.auto_guest ? '1' : '0' });
      const ws = new WebSocket(`${proto}//${location.host}/v1/audio/diarize/stream?${q}`);
      ws.binaryType = 'arraybuffer';
      LD.ws = ws;
      ws.onopen = () => { ws.send(JSON.stringify(Object.assign({ type: 'session.start', sample_rate: 16000 }, cfg))); res(ws); };
      ws.onmessage = ldOnMsg;
      ws.onerror = () => rej(new Error('WebSocket connection failed (is --stt cohere and --diarizer loaded?)'));
      ws.onclose = () => {
        rej(new Error('WebSocket closed'));
        if (LD.ws === ws) { LD.ws = null; if (LD.run) ldFinish(LD.done ? 'Stopped' : 'Error', LD.done ? '' : 'Connection closed by server'); }
      };
    });
  }
  function ldStop() {
    if (!LD.run || LD.stopping) return;
    LD.stopping = true;
    ldCleanupAudio();
    const ws = LD.ws;
    if (ws && ws.readyState === 1) {
      if (LD.buf.length) { ldSendPcm(LD.buf); LD.sent += LD.buf.length; LD.buf = new Int16Array(0); }
      ws.send(JSON.stringify({ type: 'session.stop' }));
      ldSetState('Finalizing');
      LD.stopT = setTimeout(() => ldFinish('Stopped', 'Server did not confirm the final transcript in time.'), 30000);
    } else ldFinish('Stopped');
  }
  async function ldStartMic() {
    if (!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia)) { ldNote('Microphone capture needs HTTPS or localhost.'); return; }
    ldBegin('mic');
    try {
      LD.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false, autoGainControl: true } });
      await ldOpen();
    } catch (e) { ldFinish('Error', (e && e.message) || String(e)); return; }
    if (!LD.run || LD.stopping) { ldCleanupAudio(); return; }
    LD.ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (LD.ctx.state === 'suspended') await LD.ctx.resume();
    const src = LD.ctx.createMediaStreamSource(LD.stream);
    LD.proc = LD.ctx.createScriptProcessor(2048, 1, 1);
    LD.rs = ldResampler(LD.ctx.sampleRate);
    LD.proc.onaudioprocess = e => { if (LD.run && LD.mode === 'mic' && !LD.stopping && LD.rs) ldPushI16(ldToI16(LD.rs(e.inputBuffer.getChannelData(0)))); };
    const mute = LD.ctx.createGain(); mute.gain.value = 0;
    src.connect(LD.proc); LD.proc.connect(mute); mute.connect(LD.ctx.destination);
  }
  async function ldDecode(file) {
    const ac = new (window.AudioContext || window.webkitAudioContext)();
    let buf;
    try { buf = await ac.decodeAudioData(await file.arrayBuffer()); } finally { ac.close(); }
    const OC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const off = new OC(1, Math.max(1, Math.ceil(buf.duration * 16000)), 16000);
    const s = off.createBufferSource();
    s.buffer = buf; s.connect(off.destination); s.start();
    return ldToI16((await off.startRendering()).getChannelData(0));
  }
  async function ldStartFile(file) {
    ldBegin('file');
    let pcm;
    try { pcm = await ldDecode(file); await ldOpen(); }
    catch (e) { ldFinish('Error', (e && e.message) || 'Could not decode this audio file.'); return; }
    if (!LD.run || LD.stopping) return;
    ldNote(file.name + ' (' + (pcm.length / 16000).toFixed(1) + ' s)');
    const speed = Number($('ldSpeed').value) || 1, t0 = performance.now();
    for (let i = 0; i * LD_FRAME < pcm.length && LD.run && !LD.stopping; i++) {
      if (!LD.ws || LD.ws.readyState !== 1) break;
      const c = pcm.subarray(i * LD_FRAME, Math.min(pcm.length, (i + 1) * LD_FRAME));
      ldSendPcm(c); LD.sent += c.length;
      while (LD.ws && LD.ws.bufferedAmount > 524288) await ldSleep(10);
      const wait = t0 + (i + 1) * 100 / speed - performance.now();
      if (wait > 2) await ldSleep(wait);
    }
    if (LD.run && !LD.stopping) ldStop();
  }
  $('ldMic').onclick = () => { if (LD.run) ldStop(); else ldStartMic(); };
  $('ldFileBtn').onclick = () => { if (LD.run) ldStop(); else $('ldFile').click(); };
  $('ldFile').onchange = () => { const f = $('ldFile').files[0]; $('ldFile').value = ''; if (f) ldStartFile(f); };
  window.addEventListener('beforeunload', () => { try { if (LD.ws) LD.ws.close(); } catch {} });

  // ---- export ----
  const ldList = () => [...LD.segs.values()].filter(s => (s.text || '').trim()).sort((a, b) => a.start_ms - b.start_ms);
  function ldTs(ms, sep) {
    ms = Math.max(0, Math.round(ms));
    return ldPad(Math.floor(ms / 3600000)) + ':' + ldPad(Math.floor(ms / 60000) % 60) + ':' + ldPad(Math.floor(ms / 1000) % 60) + sep + String(ms % 1000).padStart(3, '0');
  }
  const ldSrt = () => ldList().map((s, i) => (i + 1) + '\n' + ldTs(s.start_ms, ',') + ' --> ' + ldTs(s.end_ms, ',') + '\n' + ldName(ldSlot(s), s) + ': ' + s.text.trim() + '\n').join('\n');
  const ldVtt = () => 'WEBVTT\n\n' + ldList().map(s => ldTs(s.start_ms, '.') + ' --> ' + ldTs(s.end_ms, '.') + '\n<v ' + ldName(ldSlot(s), s) + '>' + s.text.trim() + '\n').join('\n');
  const ldPlain = () => ldList().map(s => '[' + ldClockMs(s.start_ms) + '] ' + ldName(ldSlot(s), s) + ': ' + s.text.trim()).join('\n');
  function ldJson() {
    const speakers = Object.values(LD.roster).map(r => ({ slot: r.slot, label: r.label || '', display_name: ldName(r.slot), is_guest: ldIsGuest(r.slot), score: r.score === undefined ? null : r.score }));
    const segments = ldList().map(s => Object.assign({}, s, { display_name: ldName(ldSlot(s), s), is_guest: ldIsGuest(ldSlot(s), s) }));
    return JSON.stringify({ audio_s: Math.max(LD.audioS, LD.sent / 16000), speakers, segments }, null, 2);
  }
  function ldDownload(ext, text, type) {
    if (!ldList().length) { ldNote('Nothing to export yet.'); return; }
    const d = new Date();
    const name = 'live-diarize-' + d.getFullYear() + ldPad(d.getMonth() + 1) + ldPad(d.getDate()) + '-' + ldPad(d.getHours()) + ldPad(d.getMinutes()) + ldPad(d.getSeconds()) + '.' + ext;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }
  $('ldSrt').onclick = () => ldDownload('srt', ldSrt(), 'application/x-subrip');
  $('ldVtt').onclick = () => ldDownload('vtt', ldVtt(), 'text/vtt');
  $('ldJson').onclick = () => ldDownload('json', ldJson(), 'application/json');
  $('ldCopy').onclick = async () => {
    const t = ldPlain();
    if (!t) { ldNote('Nothing to copy yet.'); return; }
    try { await navigator.clipboard.writeText(t); }
    catch { const ta = document.createElement('textarea'); ta.value = t; document.body.appendChild(ta); ta.select(); try { document.execCommand('copy'); } catch {} ta.remove(); }
    ldNote('Transcript copied (' + ldList().length + ' turns).');
  };
  $('ldClear').onclick = () => {
    if (!LD.run) { ldReset(); ldNote(''); return; }
    const cut = Math.max(LD.audioS * 1000, LD.tlEnd);
    const keep = LD.roster, sent = LD.sent, buf = LD.buf, aud = LD.audioS;
    ldReset(); LD.roster = keep; LD.cut = cut; LD.sent = sent; LD.buf = buf; LD.audioS = aud; LD.tlEnd = cut;
    for (const r of Object.values(keep)) LD.seen.add(r.slot);
    ldPills();
  };
  ldUi(); ldPills(); ldEmpty(); ldDraw();
)LVUI";
        s += R"LVUI(
  // =========================================================================
  // TAB 7: FULL-DUPLEX TALK (EdgeIn-Omni-2B + Hybrid Cloned Voices)
  // =========================================================================
  const DX = {
    ws: null, callOn: false, ctx: null, stream: null, proc: null, rs: null,
    playCtx: null, nextPlay: 0, activeSrcs: [], curGen: 0, playing: false,
    youHist: new Array(44).fill(0), aiHist: new Array(44).fill(0),
    msgEls: new Map(), sendBuf: new Int16Array(0), playTimer: null,
    brainTouched: false, progressGen: 0
  };
  function dxNote(m) { const el = $('dxNote'); if (el) el.textContent = m; }
  function dxDrawWave(cvId, hist, colorA, colorB) {
    const cv = $(cvId); if (!cv) return;
    const g = cv.getContext('2d'), W = cv.width, H = cv.height;
    g.clearRect(0, 0, W, H);
    const cols = hist.length, rows = 7, cw = W / cols, rh = H / rows;
    for (let c = 0; c < cols; c++) {
      const lvl = Math.min(1, hist[c] * 5.2);
      const half = Math.max(0, Math.round(lvl * 3.4));
      for (let r = 0; r < rows; r++) {
        const dist = Math.abs(r - 3);
        const on = dist <= half && lvl > 0.03;
        g.fillStyle = on ? (dist <= 1 ? colorA : colorB) : 'rgba(255,255,255,0.09)';
        g.beginPath();
        g.arc(c * cw + cw * 0.5, r * rh + rh * 0.5, on ? 2.7 : 1.5, 0, Math.PI * 2);
        g.fill();
      }
    }
  }
  function dxRedraw() {
    dxDrawWave('dxCvYou', DX.youHist, '#34d399', '#a7f3d0');
    dxDrawWave('dxCvAi', DX.aiHist, '#fb923c', '#fed7aa');
  }
  function dxPushHist(arr, val) { arr.shift(); arr.push(val); dxRedraw(); }
  function dxSendCfg() {
    const v = $('dxVoice').value, b = $('dxBrain').value, eg = $('dxEchoGuard').checked;
    $('dxModePill').textContent = v + ' / ' + b;
    $('dxAiOrb').textContent = v === 'edgein' ? 'EI' : v.slice(0, 3).toUpperCase();
    if (DX.ws && DX.ws.readyState === 1) {
      DX.ws.send(JSON.stringify({ type: 'session.config', voice: v, brain: b, echo_guard: eg }));
    }
  }
  function dxStopAudio(sendCancel) {
    for (const src of DX.activeSrcs) { try { src.stop(); src.disconnect(); } catch {} }
    DX.activeSrcs = [];
    if (DX.playCtx) DX.nextPlay = DX.playCtx.currentTime;
    if (DX.playing) {
      DX.playing = false;
      $('dxBtnStop').disabled = true;
      if (DX.ws && DX.ws.readyState === 1) DX.ws.send(JSON.stringify({ type: 'playback.state', playing: false }));
    }
    if (sendCancel && DX.ws && DX.ws.readyState === 1) {
      DX.ws.send(JSON.stringify({ type: 'turn.cancel' }));
    }
  }
  function dxPlayPcm(buf) {
    const dv = new DataView(buf);
    if (buf.byteLength < 10) return;
    const sr = dv.getUint32(0, true), gid = dv.getUint32(4, true);
    if (gid < DX.curGen) return;
    DX.curGen = gid;
    const i16 = new Int16Array(buf, 8);
    if (!i16.length) return;
    if (!DX.playCtx) DX.playCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (DX.playCtx.state === 'suspended') DX.playCtx.resume();
    const ab = DX.playCtx.createBuffer(1, i16.length, sr);
    const ch = ab.getChannelData(0);
    let e = 0;
    for (let i = 0; i < i16.length; i++) { const v = i16[i] / 32768; ch[i] = v; e += v * v; }
    dxPushHist(DX.aiHist, Math.sqrt(e / i16.length));
    const src = DX.playCtx.createBufferSource();
    src.buffer = ab;
    src.connect(DX.playCtx.destination);
    const now = DX.playCtx.currentTime;
    if (DX.nextPlay < now + 0.015) DX.nextPlay = now + 0.015;
    src.start(DX.nextPlay);
    DX.nextPlay += ab.duration;
    DX.activeSrcs.push(src);
    if (!DX.playing) {
      DX.playing = true;
      $('dxBtnStop').disabled = false;
      if (DX.ws && DX.ws.readyState === 1) DX.ws.send(JSON.stringify({ type: 'playback.state', playing: true }));
    }
    src.onended = () => {
      const idx = DX.activeSrcs.indexOf(src);
      if (idx >= 0) DX.activeSrcs.splice(idx, 1);
      if (!DX.activeSrcs.length && DX.playing) {
        DX.playing = false;
        $('dxBtnStop').disabled = true;
        if (DX.ws && DX.ws.readyState === 1) DX.ws.send(JSON.stringify({ type: 'playback.state', playing: false }));
      }
    };
  }
  function dxAppendMsg(role, gid, text, meta) {
    const box = $('dxChat');
    if (box.firstElementChild && box.firstElementChild.classList.contains('note')) box.innerHTML = '';
    const key = role + ':' + gid;
    let el = DX.msgEls.get(key);
    if (!el) {
      el = document.createElement('div');
      el.className = 'dx-msg ' + (role === 'user' ? 'u' : 'a');
      el.innerHTML = '<div class="dx-meta"></div><div class="dx-body"></div>';
      box.appendChild(el);
      DX.msgEls.set(key, el);
    }
    if (meta) el.querySelector('.dx-meta').textContent = meta;
    el.querySelector('.dx-body').textContent = text;
    box.scrollTop = box.scrollHeight;
  }
  function dxEnsureWs() {
    if (DX.ws && DX.ws.readyState === 1) return Promise.resolve(DX.ws);
    return new Promise((res, rej) => {
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${proto}//${location.host}/v1/realtime/edgein`);
      ws.binaryType = 'arraybuffer';
      DX.ws = ws;
      ws.onopen = () => { dxSendCfg(); res(ws); };
      ws.onerror = () => rej(new Error('Could not connect to /v1/realtime/edgein (is --edgein-dir loaded?)'));
      ws.onclose = () => {
        DX.ws = null;
        if (DX.callOn) dxStopCall('Disconnected.');
        else $('dxStatus').textContent = 'Idle';
      };
      ws.onmessage = ev => {
        if (typeof ev.data !== 'string') { dxPlayPcm(ev.data); return; }
        let m; try { m = JSON.parse(ev.data); } catch { return; }
        if (m.type === 'session.ready') {
          $('dxStatus').textContent = 'Connected (' + m.backend + ')';
          const optAuto = $('dxBrain').querySelector('option[value="auto"]');
          if (optAuto) optAuto.disabled = !m.agent;
          const optAg = $('dxBrain').querySelector('option[value="agent"]');
          if (optAg) optAg.disabled = !m.agent;
          const optLlm = $('dxBrain').querySelector('option[value="llm"]');
          if (optLlm) optLlm.disabled = !m.llm;
          if (!DX.brainTouched) {
            $('dxBrain').value = m.agent ? 'auto' : 'edgein';
            dxSendCfg();
          }
          if (m.mic_tap) {
            $('dxMicSrc').value = 'tap';
            $('dxEchoGuard').checked = true;
          } else {
            $('dxMicSrc').value = 'browser';
          }
          const extras = [m.dpdfnet ? 'DPDFNet denoise' : '', m.owner_barge_in ? 'owner-verified barge-in' : ''].filter(Boolean).join(' + ');
          const brains = [m.agent ? 'Jarvis Agent (Web Search + Home + Memory)' : '', m.llm ? 'Qwen4-35B' : ''].filter(Boolean).join(' + ');
          if (!m.tts_proxy && !m.agent) dxNote('Running standalone EdgeIn-Omni-2B.');
          else dxNote('Ready! Room ReSpeaker mic' + (extras ? ' (' + extras + ')' : '') + ' + EdgeIn' + (m.tts_proxy ? ' + custom voices' : '') + (brains ? ' + ' + brains : '') + '.');
        } else if (m.type === 'mic.active') {
          dxNote('Live ReSpeaker room mic streaming! Talk naturally to the ReSpeaker.');
        } else if (m.type === 'duplex.state') {
          if (typeof m.rms === 'number') dxPushHist(DX.youHist, m.rms);
          if (!DX.playing) dxPushHist(DX.aiHist, 0);
          $('dxStatus').textContent = m.state + (m.playing ? ' (AI talking)' : '');
          if (typeof m.tick_ms === 'number') $('dxTickPill').textContent = 'Tick: ' + m.tick_ms.toFixed(0) + ' ms';
          if (Array.isArray(m.probs)) {
            for (let i = 0; i < 6; i++) {
              const pct = Math.round((m.probs[i] || 0) * 100);
              $('dxP' + i).textContent = pct + '%';
              $('dxF' + i).style.width = pct + '%';
            }
          }
        } else if (m.type === 'duplex.decision') {
          $('dxDecPill').textContent = m.action + (m.reason ? ' (' + m.reason + ')' : '');
        } else if (m.type === 'audio.stop') {
          DX.curGen = Math.max(DX.curGen, m.gen_id || 0);
          dxStopAudio(false);
          if (m.reason === 'barge_in') dxNote('Barge-in triggered. Listening to you...');
        } else if (m.type === 'turn.user') {
          dxAppendMsg('user', m.gen_id, m.text, 'You');
        } else if (m.type === 'turn.progress') {
          const lbl = (m.label || 'Working') + '...';
          $('dxStatus').textContent = lbl;
          const el = DX.msgEls.get('ai:' + m.gen_id);
          if (!el || DX.progressGen === m.gen_id) {
            DX.progressGen = m.gen_id;
            dxAppendMsg('ai', m.gen_id, lbl, $('dxVoice').value + ' / ' + $('dxBrain').value + ' | ' + (m.tool || m.kind || 'agent'));
          }
        } else if (m.type === 'turn.assistant.delta') {
          const el = DX.msgEls.get('ai:' + m.gen_id);
          const prev = (el && DX.progressGen !== m.gen_id) ? el.querySelector('.dx-body').textContent : '';
          if (DX.progressGen === m.gen_id) DX.progressGen = 0;
          dxAppendMsg('ai', m.gen_id, prev + (m.delta || ''), $('dxVoice').value + ' / ' + $('dxBrain').value);
        } else if (m.type === 'turn.assistant.done') {
          if (DX.progressGen === m.gen_id) DX.progressGen = 0;
          const meta = m.voice + ' / ' + m.brain + ' | TTFA ' + Math.round(m.ttfa_ms || 0) + ' ms | total ' + Math.round(m.total_ms || 0) + ' ms';
          dxAppendMsg('ai', m.gen_id, m.text, meta);
        } else if (m.type === 'error') {
          dxNote('Error: ' + m.message);
        }
      };
    });
  }
  async function dxStartCall() {
    try {
      const ws = await dxEnsureWs();
      if (!DX.playCtx) DX.playCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (DX.playCtx.state === 'suspended') await DX.playCtx.resume();
      const srcMode = $('dxMicSrc').value;
      if (srcMode === 'tap') {
        DX.callOn = true;
        ws.send(JSON.stringify({ type: 'mic.start', source: 'tap' }));
        $('dxBtnCall').textContent = 'Hang Up';
        $('dxBtnCall').className = 'danger fit';
        dxNote('Connecting to live room ReSpeaker mic...');
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Browser blocked mic API here (switch Microphone to Room ReSpeaker Mic, or open in Brave/Chrome).');
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(2048, 1, 1);
      const rs = ldResampler(ctx.sampleRate);
      DX.stream = stream; DX.ctx = ctx; DX.proc = proc; DX.rs = rs; DX.callOn = true; DX.sendBuf = new Int16Array(0);
      proc.onaudioprocess = ev => {
        if (!DX.callOn || !DX.ws || DX.ws.readyState !== 1) return;
        const f16 = rs(ev.inputBuffer.getChannelData(0));
        const i16 = ldToI16(f16);
        const merged = new Int16Array(DX.sendBuf.length + i16.length);
        merged.set(DX.sendBuf); merged.set(i16, DX.sendBuf.length);
        let o = 0;
        while (merged.length - o >= 2560) {
          DX.ws.send(merged.slice(o, o + 2560));
          o += 2560;
        }
        DX.sendBuf = merged.slice(o);
      };
      src.connect(proc); proc.connect(ctx.destination);
      $('dxBtnCall').textContent = 'Hang Up';
      $('dxBtnCall').className = 'danger fit';
      dxNote('Live full-duplex call active. Speak naturally or try interrupting mid-sentence!');
    } catch (err) {
      const hint = (err && err.name === 'NotFoundError')
        ? 'No microphone detected on this machine (SER7 has no mic plugged in). Plug in a mic, open from your laptop/phone with a mic, or use Send Text above.'
        : ('Mic error: ' + (err && err.message ? err.message : String(err)));
      dxStopCall(hint, false);
    }
  }
  function dxStopCall(msg, sendCancel = true) {
    const wasActive = DX.callOn || DX.playing;
    DX.callOn = false;
    if (DX.ws && DX.ws.readyState === 1) {
      try { DX.ws.send(JSON.stringify({ type: 'mic.stop' })); } catch {}
    }
    dxStopAudio(sendCancel && wasActive);
    try { if (DX.stream) DX.stream.getTracks().forEach(t => t.stop()); } catch {}
    try { if (DX.proc) { DX.proc.onaudioprocess = null; DX.proc.disconnect(); } } catch {}
    try { if (DX.ctx) DX.ctx.close(); } catch {}
    DX.stream = null; DX.proc = null; DX.ctx = null;
    $('dxBtnCall').textContent = 'Start Call';
    $('dxBtnCall').className = 'fit';
    $('dxStatus').textContent = DX.ws ? 'Connected (mic off)' : 'Idle';
    if (msg) dxNote(msg);
  }
  $('dxBtnCall').onclick = () => { if (DX.callOn) dxStopCall('Call ended.'); else dxStartCall(); };
  $('dxBtnStop').onclick = () => dxStopAudio(true);
  $('dxBtnClear').onclick = () => {
    dxStopAudio(true);
    $('dxChat').innerHTML = '<div class="note">Cleared. Start speaking or send a message.</div>';
    DX.msgEls.clear();
    if (DX.ws && DX.ws.readyState === 1) DX.ws.send(JSON.stringify({ type: 'turn.clear' }));
  };
  $('dxVoice').onchange = dxSendCfg;
  $('dxBrain').onchange = () => { DX.brainTouched = true; dxSendCfg(); };
  $('dxEchoGuard').onchange = dxSendCfg;
  $('dxMicSrc').onchange = () => { $('dxEchoGuard').checked = ($('dxMicSrc').value === 'tap'); dxSendCfg(); };
  async function dxSendText() {
    const t = $('dxTextIn').value.trim();
    if (!t) return;
    $('dxTextIn').value = '';
    try {
      const ws = await dxEnsureWs();
      dxSendCfg();
      ws.send(JSON.stringify({ type: 'turn.text', text: t }));
    } catch (err) { dxNote(err.message); }
  }
  $('dxBtnSend').onclick = dxSendText;
  $('dxTextIn').onkeydown = ev => { if (ev.key === 'Enter') dxSendText(); };
  dxRedraw();
)LVUI";
        s += R"LVUI(})();
</script>
</body>
</html>
)LVUI";
        return s;
    }();
    return html;
}

} // namespace llama_voice
