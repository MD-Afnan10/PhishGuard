"""
Build the complete CSE 4531 Project Report PDF for PhishGuard.

Reads all verified metrics and 300-DPI PNG figures directly from the repository,
generates clean print-styled HTML with native OpenType Bangla rendering, and compiles
it to `docs/PhishGuard_Project_Report.pdf` using headless Microsoft Edge / Google Chrome.
"""

from __future__ import annotations

import base64
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "results" / "figures"
DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = DOCS_DIR / "PhishGuard_Project_Report.pdf"
TMP_HTML = DOCS_DIR / "_report_source.html"


def img_data_uri(filename: str) -> str:
    p = FIG_DIR / filename
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def find_browser() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    for name in ("msedge", "chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("No headless Edge/Chrome binary found for PDF rendering.")


def build_html() -> str:
    fig1 = img_data_uri("fig1_rq1_to_rq4_f1_comparison.png")
    fig2 = img_data_uri("fig2_fpr_tradeoff_comparison.png")
    fig3 = img_data_uri("fig3_per_language_f1_rq4.png")
    fig4 = img_data_uri("fig4_roc_curves_rq3_rq4.png")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>PhishGuard — CSE 4531 Project Report</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 17mm 19mm 17mm;
    @top-left {{
      content: "PhishGuard: Explainable Multilingual Phishing & Scam SMS Detection";
      font-family: "Segoe UI", "Calibri", sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @top-right {{
      content: "CSE 4531 · Group G-03";
      font-family: "Segoe UI", "Calibri", sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @bottom-center {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", "Calibri", sans-serif;
      font-size: 8pt;
      color: #475569;
    }}
  }}
  @page :first {{
    margin: 16mm 17mm 16mm 17mm;
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-center {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Calibri", "Segoe UI", "Nirmala UI", sans-serif;
    font-size: 10pt;
    line-height: 1.48;
    color: #1e293b;
    margin: 0;
  }}

  /* Cover Page */
  .cover {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    height: 258mm;
    overflow: hidden;
  }}
  .cover-top {{
    border-top: 5px solid #0f172a;
    padding-top: 10px;
  }}
  .uni-header {{
    text-align: center;
    margin-bottom: 14px;
  }}
  .uni-name {{
    font-size: 13pt;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #0f172a;
  }}
  .dept-name {{
    font-size: 10pt;
    color: #475569;
    margin-top: 2px;
  }}
  .course-pill {{
    display: inline-block;
    margin-top: 8px;
    padding: 3px 13px;
    border-radius: 999px;
    background: #e0f2fe;
    color: #0369a1;
    font-weight: 700;
    font-size: 8.6pt;
    letter-spacing: 0.03em;
  }}
  .title-block {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #ffffff;
    padding: 20px 22px;
    border-radius: 12px;
    margin: 8px 0 14px;
  }}
  .title-block .kicker {{
    font-size: 8.2pt;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #7dd3fc;
    font-weight: 700;
    margin-bottom: 6px;
  }}
  .title-block h1 {{
    margin: 0;
    font-family: "Cambria", "Georgia", serif;
    font-size: 20pt;
    line-height: 1.2;
    color: #ffffff;
    border: none;
    padding: 0;
  }}
  .title-block .sub {{
    margin-top: 8px;
    font-size: 9.6pt;
    color: #cbd5e1;
  }}

  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 9px;
    margin: 10px 0 14px;
  }}
  .kpi {{
    border: 1px solid #cbd5e1;
    border-top: 3px solid #0284c7;
    border-radius: 8px;
    padding: 8px 9px;
    background: #f8fafc;
    text-align: center;
  }}
  .kpi.green {{ border-top-color: #059669; }}
  .kpi.purple {{ border-top-color: #7c3aed; }}
  .kpi.amber {{ border-top-color: #d97706; }}
  .kpi .val {{ font-size: 14.5pt; font-weight: 800; color: #0f172a; line-height: 1.15; }}
  .kpi .lbl {{ font-size: 7.4pt; color: #475569; margin-top: 3px; line-height: 1.22; }}

  .abstract-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0f172a;
    border-radius: 8px;
    padding: 11px 14px;
    margin: 6px 0 10px;
  }}
  .abstract-box h3 {{
    margin: 0 0 5px;
    font-size: 9.6pt;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #0f172a;
  }}
  .abstract-box p {{
    margin: 0;
    font-size: 9.1pt;
    line-height: 1.42;
    text-align: justify;
  }}

  .meta-cards {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    border-top: 1px solid #cbd5e1;
    padding-top: 10px;
    margin-top: 8px;
  }}
  .meta-card {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 9px 13px;
    font-size: 9pt;
    line-height: 1.4;
  }}
  .meta-card .hd {{
    font-size: 7.6pt;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748b;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .meta-card strong {{ color: #0f172a; }}
  .cover-footer {{
    text-align: center;
    font-size: 8.2pt;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    padding-top: 6px;
    margin-top: 10px;
  }}

  /* Headings & Body */
  h2 {{
    font-family: "Cambria", "Georgia", serif;
    font-size: 13.5pt;
    color: #0f172a;
    border-bottom: 1.5px solid #0284c7;
    padding-bottom: 3px;
    margin: 18px 0 9px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.6pt;
    color: #0369a1;
    margin: 12px 0 5px;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8px;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 9px 18px;
    padding: 0;
  }}
  li {{ margin-bottom: 4px; }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.6pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0 13px;
    font-size: 8.6pt;
    page-break-inside: avoid;
  }}
  th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 6px 7px;
    border: 1px solid #0f172a;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.16);
    color: #ffffff;
    padding: 1px 4px;
  }}
  td {{
    padding: 5.5px 7px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  td.num, th.num {{ text-align: right; }}
  td.center, th.center {{ text-align: center; }}
  .best {{ font-weight: 700; color: #047857; background: #ecfdf5 !important; }}
  .warn-cell {{ font-weight: 700; color: #b91c1c; background: #fef2f2 !important; }}
  .bn-sample {{
    font-family: "Nirmala UI", "Segoe UI", sans-serif;
    font-size: 8.5pt;
    line-height: 1.45;
  }}

  /* Callouts & Figures */
  .callout {{
    background: #f0f9ff;
    border: 1px solid #bae6fd;
    border-left: 4px solid #0284c7;
    border-radius: 6px;
    padding: 9px 12px;
    margin: 9px 0 12px;
    font-size: 9.2pt;
    page-break-inside: avoid;
  }}
  .callout.green {{ background: #ecfdf5; border-color: #a7f3d0; border-left-color: #059669; }}
  .callout.amber {{ background: #fffbeb; border-color: #fde68a; border-left-color: #d97706; }}

  .figure {{
    margin: 11px 0 14px;
    text-align: center;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 4px;
    background: #ffffff;
  }}
  .fig-cap {{
    font-size: 8.5pt;
    color: #475569;
    margin-top: 5px;
    font-style: italic;
  }}
  .arch-wrap {{
    margin: 10px 0 14px;
    padding: 10px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    background: #f8fafc;
    page-break-inside: avoid;
  }}
  .page-break {{ page-break-before: always; }}
  .refs p {{
    font-size: 8.6pt;
    line-height: 1.42;
    padding-left: 22px;
    text-indent: -22px;
    margin-bottom: 5px;
    text-align: left;
  }}
</style>
</head>
<body>

<!-- ==================== COVER PAGE ==================== -->
<div class="cover">
  <div class="cover-top">
    <div class="uni-header">
      <div class="uni-name">United International University</div>
      <div class="dept-name">Department of Computer Science and Engineering (CSE)</div>
      <div class="course-pill">CSE 4531: Computer Security &middot; Section H &middot; Group G-03 &middot; Final Project Report</div>
    </div>

    <div class="title-block">
      <div class="kicker">Final Research &amp; Implementation Report</div>
      <h1>PhishGuard: Explainable Multilingual Phishing and Scam Message Detection</h1>
      <div class="sub">Cross-Origin Generalization, Template-Leak-Free Evaluation, and Plain-Language Suspicious-Cue Explanation Across Bangla, Banglish, Code-Mixed, and English SMS</div>
    </div>

    <div class="kpi-row">
      <div class="kpi green">
        <div class="val">99.5%</div>
        <div class="lbl">RQ4 Recall on AI-Paraphrased Scams (XLM-RoBERTa, F1 0.952)</div>
      </div>
      <div class="kpi">
        <div class="val">0.986</div>
        <div class="lbl">In-Domain Multilingual F1 (1.08% FPR, n = 3,017)</div>
      </div>
      <div class="kpi purple">
        <div class="val">89.7%</div>
        <div class="lbl">RQ3 Recall on 100% Unseen Mendeley Dataset (+26.4 pts vs TF-IDF)</div>
      </div>
      <div class="kpi amber">
        <div class="val">12–36 ms</div>
        <div class="lbl">Local Offline GPU Inference + Defanged Cue Explanations</div>
      </div>
    </div>

    <div class="abstract-box">
      <h3>Abstract</h3>
      <p>
        SMS phishing (smishing) remains one of the most effective social-engineering vectors because text messages are inexpensive to send and exhibit open rates near 99%. Existing academic detectors and commercial filters are predominantly English-centric, evaluated on decade-old template-overlapping datasets, untested against fluent generative-AI scams or AI-paraphrased evasion, and opaque to end users. We design, implement, and evaluate <strong>PhishGuard</strong>, a fully local, explainable multilingual smishing detector covering <strong>Bangla</strong>, <strong>Banglish</strong> (Romanized Bangla), <strong>Code-Mixed</strong>, and <strong>English</strong> SMS. We combine three public corpora (18,216 raw messages) with a controlled synthetic benchmark of 1,200 AI-generated messages (including 336 hard-negative benign transactional alerts across 12 scenarios) and 400 AI-paraphrased held-out human messages using strictly fictional brands and defanged links. Using TF-IDF template clustering (cosine &ge; 0.85), we uncover and eliminate <strong>343 near-duplicate template clusters (926 rows)</strong> leaking across an existing benchmark's official splits and enforce zero train-to-paraphrase leakage. Across four cross-origin research questions (RQ1&ndash;RQ4), we compare four models in isolated pipelines: a multilingual rule-based heuristic baseline, Word+Char TF-IDF + Logistic Regression, fine-tuned <code>xlm-roberta-base</code>, and fine-tuned <code>google/muril-base-cased</code>. Our flagship <strong>XLM-RoBERTa</strong> model achieves <strong>0.9858 F1</strong> (1.08% FPR) on human multilingual SMS, <strong>0.8083 F1</strong> (89.7% recall, 3.19% FPR, 0.986 ROC-AUC) on the completely unseen Mendeley smishing dataset (RQ3), and <strong>0.9522 F1</strong> (99.5% recall) on AI-paraphrased multilingual scams (RQ4). Finally, we deploy an offline FastAPI prototype that pairs calibrated risk scores with plain-language multilingual cues, inline span highlighting, and automatic URL defanging.
      </p>
    </div>
  </div>

  <div>
    <div class="meta-cards">
      <div class="meta-card">
        <div class="hd">Submitted By (Group G-03)</div>
        <strong>Md. Tasnim Islam Tanveer</strong><br />ID: 0112310328 &middot; Dept. of CSE, UIU<br /><br />
        <strong>Mohammed Afnan</strong><br />ID: 0112310310 &middot; Dept. of CSE, UIU
      </div>
      <div class="meta-card">
        <div class="hd">Submitted To</div>
        <strong>Mr. Azizur Rahman Anik</strong><br />
        Lecturer, Department of CSE<br />
        United International University<br /><br />
        <strong>Submission Date:</strong> December 2026
      </div>
    </div>
    <div class="cover-footer">
      Repository: <code>PhishGuard</code> &middot; Course: CSE 4531 Computer Security (Section H) &middot; Hardware: NVIDIA GeForce RTX 2060 (6 GB VRAM, FP16)
    </div>
  </div>
</div>

<!-- ==================== SECTION 1 ==================== -->
<h2>1. Introduction</h2>
<p>
  Smishing (SMS phishing) deceives recipients into clicking malicious URLs, calling attacker-controlled numbers, disclosing one-time passwords (OTPs) or mobile-wallet PINs, or sending advance fees. SMS is particularly attractive to adversaries because distribution is low-cost and recipients read nearly every text message: prior research reports open rates around 99% for SMS compared to 28&ndash;33% for email [3]. Phishing accounted for 90% of US data breaches in 2021, 74% of organizations reported smishing attacks [1], and in a controlled field experiment involving 265 participants, 16.92% interacted with a first simulated smishing message while 12.82% still fell for a second attempt [2].
</p>
<p>
  In Bangladesh and South Asia, real-world SMS communication rarely conforms to clean English prose. Legitimate alerts and scams alike are written in <strong>Bangla Unicode script</strong>, <strong>Banglish</strong> (Bangla written phonetically in Latin letters, e.g., <em>"apnar account bondho hoye jabe"</em>), <strong>English</strong>, and <strong>code-mixed Bangla&ndash;English</strong>. Compounding this linguistic gap, modern generative AI enables attackers to craft fluent, typo-free scam messages from scratch or paraphrase existing scam templates so they evade keyword lists and surface heuristics.
</p>
<p>
  <strong>PhishGuard</strong> addresses these limitations through four concrete deliverables:
</p>
<ul>
  <li><strong>Multilingual &amp; Cross-Origin Dataset Pipeline:</strong> Integrates three public datasets with a privacy-safe synthetic benchmark of 1,200 AI-generated messages (with hard-negative legitimate alerts) and 400 AI-paraphrased held-out messages, normalized with zero clickable URLs and strict template/source-grouped splits.</li>
  <li><strong>Systematic RQ1&ndash;RQ4 Model Benchmark:</strong> Evaluates four distinct detection paradigms &mdash; multilingual rule heuristics, Word+Char TF-IDF Logistic Regression, <code>xlm-roberta-base</code>, and <code>google/muril-base-cased</code> &mdash; measuring overall, per-language, and benign-subtype False Positive Rates (FPR).</li>
  <li><strong>Plain-Language Explainability:</strong> Identifies and highlights suspicious cues (links/shorteners, OTP/PIN requests, urgency threats, impersonation, reward lures, fee demands, identity requests, and callback numbers) while recognizing legitimate protective disclaimers (e.g., <em>"Never share your OTP/PIN"</em>).</li>
  <li><strong>Offline Web Prototype:</strong> A local FastAPI web interface where users paste a message and receive a verdict, calibrated risk score, defanged preview, highlighted cues, and live 4-model comparison without contacting external infrastructure.</li>
</ul>

<!-- ==================== SECTION 2 ==================== -->
<h2>2. Literature Review &amp; Research Gaps</h2>
<p>
  We reviewed six closely related studies spanning empirical evaluations of commercial protection and academic smishing detection systems, alongside the foundational 2011 SMS spam corpus [7]:
</p>
<ul>
  <li><strong>Commercial Anti-Smishing Evaluations:</strong> Timko and Rahman [1] tested 5 mobile carriers, 5 bulk-messaging platforms, and 10 anti-smishing apps on 20 fresh SmishTank smishing texts and 20 benign messages. The strongest carrier (T-Mobile) blocked only ~35% of smishing, Verizon blocked none, and the two apps that blocked the most smishing also blocked <strong>85&ndash;100% of benign messages</strong>. The authors explicitly emphasize that detectors must control false positives and explain <em>why</em> a message was flagged. Rahman et al. [2] further demonstrated persistent human vulnerability (16.92% initial and 12.82% repeat fall rates).</li>
  <li><strong>Academic Smishing Detectors:</strong> Akande et al. [4] built <em>SMSPROTECT</em> using rule-based RIPPER and C4.5 PART models trained on UCI SMS Spam [7] (98.08%&ndash;98.42% accuracy). Mishra and Soni's <em>DSmishSMS</em> [5] queries external search engines and page source code before classifying messages via a neural network over five heuristics (misspellings, leet words, symbols, special characters, keywords; 97.93% accuracy); their earlier <em>Smishing Detector</em> [6] chained Naive Bayes content analysis, URL filtering, source inspection, and APK checks (96.29% accuracy). Sonowal and Kuppusamy's <em>SmiDCA</em> [3] selected 20 correlation-ranked features with Random Forest, achieving 96.40% on English data but dropping roughly six points to 90.33% on non-English SMS.</li>
</ul>

<table>
  <thead>
    <tr>
      <th style="width:20%;">Identified Gap</th>
      <th style="width:42%;">Limitation in Existing Literature [1]&ndash;[7]</th>
      <th style="width:38%;">How PhishGuard Addresses It</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1. Language Coverage</strong></td>
      <td>English-centric systems; SmiDCA drops ~6 pts on non-English text; none handle Bangla, Banglish, or code-mixing.</td>
      <td>Covers Bangla, Banglish, Code-Mixed, and English with dedicated per-language F1 and FPR evaluation.</td>
    </tr>
    <tr>
      <td><strong>2. Stale &amp; Narrow Data</strong></td>
      <td>Heavy reliance on 2011 Almeida UCI spam [7] (5,574 rows; only 538 smishing texts in [5], [6]).</td>
      <td>Combines recent multilingual smishing (7,005 rows) [8], Mendeley (5,971) [5], ExAIS (5,240) [9], and 1,600 fresh AI texts.</td>
    </tr>
    <tr>
      <td><strong>3. Untested Generalization</strong></td>
      <td>Random 5/10-fold CV allows near-duplicate templates in both train and test folds; unseen sources rarely evaluated.</td>
      <td>Template-grouped splitting (cosine &ge; 0.85) eliminates 343 leaking clusters; entire Mendeley &amp; ExAIS held out in RQ3.</td>
    </tr>
    <tr>
      <td><strong>4. AI Scams &amp; Paraphrasing</strong></td>
      <td>No study evaluates fluent AI-generated scams or AI-paraphrased evasion where typo/keyword heuristics break.</td>
      <td>Dedicated cross-origin RQ1, RQ2, and paired before/after RQ4 evaluation on 1,200 AI-generated &amp; 400 AI-paraphrased texts.</td>
    </tr>
    <tr>
      <td><strong>5. No User Explanation</strong></td>
      <td>Binary spam/ham outputs only; some rely on slow or privacy-intrusive external URL/web lookups [5], [6].</td>
      <td>100% offline multilingual cue extractor with inline highlighted spans, plain-language reasons, and safe URL defanging.</td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 3 ==================== -->
<h2>3. Problem Statement &amp; Research Questions</h2>
<p>
  Current smishing detectors cannot be trusted on Bangla, Banglish, code-mixed, or generative-AI-crafted messages because they rely on English-only, template-overlapping datasets and provide no explanation of their reasoning. PhishGuard targets <strong>malicious intent rather than authorship</strong>, designing an explainable multilingual classifier evaluated across four cross-origin research questions:
</p>
<div class="callout">
  <strong>RQ1 (Human &rarr; AI):</strong> Can a model trained solely on human-written messages detect AI-generated phishing without excessive false positives?<br />
  <strong>RQ2 (AI &rarr; Human):</strong> Can a model trained solely on AI-generated messages generalize to detect real human-written phishing?<br />
  <strong>RQ3 (Mixed &rarr; Unseen Dataset):</strong> Does a model trained on combined human and AI messages generalize to completely unseen external datasets and unseen scam scenarios?<br />
  <strong>RQ4 (Mixed &rarr; AI-Paraphrased):</strong> Does a model trained on mixed origins remain robust when held-out human scams and legitimate messages are fluently paraphrased by generative AI?
</div>

<!-- ==================== SECTION 4 ==================== -->
<h2>4. Dataset Engineering &amp; Leak-Free Splitting Methodology</h2>

<h3>4.1 Public &amp; Controlled Synthetic Corpora</h3>
<p>
  We selected three open-licensed public SMS corpora (totaling <strong>18,216 raw messages</strong>) plus two controlled synthetic datasets (<strong>1,600 messages</strong>) authored strictly with fictional brands (e.g., <em>TakaPay</em>, <em>PayBangla</em>, <em>Padma Trust Bank</em>, <em>DeshExpress</em>, <em>BanglaTel</em>), fictional phone placeholders (<code>01000-XXXXXX</code>, <code>+1-555-01XX</code>, <code>16000</code>), and defanged non-routable links (<code>hxxps://...[.]invalid</code>, <code>[.]example</code>):
</p>

<table>
  <thead>
    <tr>
      <th>Dataset</th>
      <th>Origin / License</th>
      <th class="num">Raw Rows</th>
      <th class="num">Clean Unique</th>
      <th>Label Structure &amp; Experimental Role</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>bengali_sms_smishing</code> [8]</td>
      <td>Human / MIT</td>
      <td class="num">7,005</td>
      <td class="num">6,845</td>
      <td><code>smish</code> (1) vs <code>normal</code> + <code>promo</code> (0). Balanced across Bangla, Banglish, Code-Mixed, English. Core human multilingual data.</td>
    </tr>
    <tr>
      <td><code>mendeley_sms_phishing</code> [5]</td>
      <td>Human / CC BY 4.0</td>
      <td class="num">5,971</td>
      <td class="num">5,310<br /><em>(+451 spam aside)</em></td>
      <td><code>smishing</code> (477) vs <code>ham</code> (4,833). Commercial ads (451 <code>spam</code>) separated for label consistency with Bengali <code>promo</code>. 100% unseen test in RQ3.</td>
    </tr>
    <tr>
      <td><code>exais_sms</code> [9]</td>
      <td>Human / Apache 2.0</td>
      <td class="num">5,240</td>
      <td class="num">3,819</td>
      <td><code>exais_ham</code> (2,382) + <code>exais_telco_spam</code> (1,437 operator alerts/quotes). Held out strictly as an unseen real-world benign FPR stress test in RQ3.</td>
    </tr>
    <tr>
      <td><code>ai_generated</code> (Ours)</td>
      <td>AI-Written (LLM)</td>
      <td class="num">1,200</td>
      <td class="num">1,200</td>
      <td>300/lang across 12 scenarios (6 train / 2 val / 4 held-out test). 624 <code>ai_smish</code> (1) + <strong>336 hard-negative alerts</strong> (0) + 240 normal SMS (0).</td>
    </tr>
    <tr>
      <td><code>ai_paraphrased</code> (Ours)</td>
      <td>AI-Paraphrased (LLM)</td>
      <td class="num">400</td>
      <td class="num">400</td>
      <td>1-to-1 fluent rewrites of 300 held-out Bengali test + 100 held-out Mendeley rows (210 scam / 190 legit) across 4 styles. Exclusive RQ4 test set.</td>
    </tr>
  </tbody>
</table>

<p>
  <strong>Critical Data-Hygiene Findings:</strong> Manual auditing revealed two label traps that would distort naive evaluation: (i) Mendeley's 489 <code>spam</code> rows consist largely of commercial ringtone and property ads, which conflict with <code>bengali_sms_smishing</code> treating <code>promo</code> as benign (<code>0</code>); holding those 451 deduplicated ads aside keeps binary labels strictly focused on deceptive smishing vs. legitimate SMS. (ii) ExAIS_SMS labels routine telecom data-balance alerts and inspirational quotes as <code>SPAM</code> rather than phishing; we therefore use ExAIS strictly to stress-test benign False Positive Rate rather than conflating operator notices with smishing.
</p>

<h3>4.2 Safety Normalization, Anti-Shortcut Text &amp; Zero-Leakage Splits</h3>
<p>
  Every message passes through <code>src/data/build_processed_datasets.py</code> applying Unicode NFC normalization, Markdown-link unwrapping (fixing 37 raw <code>[https://...](https://...)</code> artifacts), PII redaction (<code>&lt;PHONE&gt;</code>, <code>&lt;EMAIL&gt;</code>, <code>&lt;NUM_ID&gt;</code>), and complete URL defanging (verified <strong>0 live clickable URLs</strong> across all processed splits). Crucially, we maintain dual text representations:
</p>
<ul>
  <li><code>text</code> (safe display &amp; explainability): Retains defanged URLs so rule-based link and shortener checks work transparently.</li>
  <li><code>text_model</code> (anti-shortcut ML input): Normalizes <em>all</em> URLs uniformly to <code>&lt;URL&gt;</code> or <code>&lt;URL_SHORT&gt;</code> and phone numbers to <code>&lt;PHONE&gt;</code> across both human and synthetic sets so classifiers cannot cheat on synthetic <code>[.]invalid</code> / <code>[.]example</code> domain suffixes.</li>
</ul>

<div class="callout amber">
  <strong>Template-Leakage Discovery &amp; Fix:</strong> Applying character 3&ndash;5gram TF-IDF clustering (cosine &ge; 0.85) over number-masked SMS skeletons uncovered <strong>343 near-duplicate template clusters (926 messages)</strong> spanning the official train, validation, and test splits of <code>bengali_sms_smishing</code>. Locking each cluster to a single split (priority: <code>test &gt; val &gt; train</code>) eliminated 100% of template overlap. Furthermore, all 400 parent human messages behind <code>ai_paraphrased_test</code> (logged in <code>paraphrase_seed_manifest.json</code>) are locked strictly inside <code>human_test</code> (<strong>0 in train/val</strong>) and exported as <code>rq4_original_human_paired</code> for exact paired before-vs-after paraphrase comparison.
</div>

<table>
  <thead>
    <tr>
      <th>Experiment</th>
      <th>Training Split (Rows)</th>
      <th>Validation Split (Rows)</th>
      <th>Test Split(s) (Rows)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>RQ1</strong> (Human &rarr; AI)</td>
      <td><code>human_train</code> (7,634)</td>
      <td><code>human_val</code> (1,504)</td>
      <td><code>ai_gen_test</code> (400 unseen scenarios), <code>ai_gen_all_1200</code> (1,200), <code>human_test</code> (3,017)</td>
    </tr>
    <tr>
      <td><strong>RQ2</strong> (AI &rarr; Human)</td>
      <td><code>ai_gen_train</code> (600; 6 scenarios)</td>
      <td><code>ai_gen_val</code> (200; 2 scenarios)</td>
      <td><code>human_test</code> (3,017), <code>ai_gen_test</code> (400)</td>
    </tr>
    <tr>
      <td><strong>RQ3</strong> (Mixed &rarr; Unseen)</td>
      <td><code>mixed_rq3_train</code> (4,557: Bengali + AI)</td>
      <td><code>mixed_rq3_val</code> (907)</td>
      <td><code>mendeley_unseen_all</code> (5,310), <code>exais_unseen_fpr</code> (3,819), <code>ai_gen_test</code> (400)</td>
    </tr>
    <tr>
      <td><strong>RQ4</strong> (Mixed &rarr; Paraphrased)</td>
      <td><code>mixed_all_train</code> (8,234: All Human + AI)</td>
      <td><code>mixed_all_val</code> (1,704)</td>
      <td><code>ai_paraphrased_test</code> (400) vs paired <code>rq4_original_human_paired</code> (400), <code>human_test</code> (3,017)</td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 5 ==================== -->
<h2>5. System Architecture &amp; Detection Models</h2>
<p>
  PhishGuard separates semantic classification from human-readable cue explanation while enforcing strict local privacy. Each model resides in its own isolated directory under <code>models/</code> and shares the identical evaluation harness (<code>src/common/metrics.py</code>) and normalization pipeline (<code>src/common/text_normalize.py</code>).
</p>

<div class="arch-wrap">
  <svg viewBox="0 0 860 155" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block;">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>
    <!-- Box 1 -->
    <rect x="8" y="42" width="142" height="72" rx="8" fill="#0f172a"/>
    <text x="79" y="68" fill="#7dd3fc" font-size="11" font-weight="700" text-anchor="middle" font-family="Segoe UI, sans-serif">Pasted SMS Input</text>
    <text x="79" y="85" fill="#e2e8f0" font-size="9" text-anchor="middle" font-family="Segoe UI, sans-serif">Bangla · Banglish</text>
    <text x="79" y="99" fill="#e2e8f0" font-size="9" text-anchor="middle" font-family="Segoe UI, sans-serif">Code-Mixed · English</text>

    <line x1="150" y1="78" x2="184" y2="78" stroke="#475569" stroke-width="1.8" marker-end="url(#arr)"/>

    <!-- Box 2 -->
    <rect x="188" y="34" width="160" height="88" rx="8" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.5"/>
    <text x="268" y="56" fill="#0369a1" font-size="10.5" font-weight="700" text-anchor="middle" font-family="Segoe UI, sans-serif">Safe Normalizer</text>
    <text x="268" y="73" fill="#1e293b" font-size="9" text-anchor="middle" font-family="Segoe UI, sans-serif">Unicode NFC + PII Redact</text>
    <text x="268" y="88" fill="#1e293b" font-size="9" text-anchor="middle" font-family="Segoe UI, sans-serif">URL Defang (0 Live Links)</text>
    <text x="268" y="104" fill="#0369a1" font-size="8.5" font-weight="600" text-anchor="middle" font-family="Segoe UI, sans-serif">Dual: text + text_model</text>

    <!-- Branch arrows -->
    <line x1="348" y1="56" x2="394" y2="38" stroke="#475569" stroke-width="1.6" marker-end="url(#arr)"/>
    <line x1="348" y1="100" x2="394" y2="116" stroke="#475569" stroke-width="1.6" marker-end="url(#arr)"/>

    <!-- Box 3 Top: Transformer -->
    <rect x="398" y="8" width="218" height="62" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
    <text x="507" y="29" fill="#047857" font-size="10.5" font-weight="700" text-anchor="middle" font-family="Segoe UI, sans-serif">Semantic Intent Classifier</text>
    <text x="507" y="45" fill="#1e293b" font-size="9" text-anchor="middle" font-family="Segoe UI, sans-serif">Flagship: XLM-RoBERTa (FP16)</text>
    <text x="507" y="59" fill="#475569" font-size="8.5" text-anchor="middle" font-family="Segoe UI, sans-serif">Alt: MuRIL · TF-IDF LogReg · Rules</text>

    <!-- Box 3 Bottom: Rule Explainer -->
    <rect x="398" y="84" width="218" height="62" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.6"/>
    <text x="507" y="105" fill="#b45309" font-size="10.5" font-weight="700" text-anchor="middle" font-family="Segoe UI, sans-serif">Multilingual Cue Explainer</text>
    <text x="507" y="121" fill="#1e293b" font-size="9" text-anchor="middle" font-family="Segoe UI, sans-serif">8 Weighted Cue Families + Spans</text>
    <text x="507" y="135" fill="#475569" font-size="8.5" text-anchor="middle" font-family="Segoe UI, sans-serif">Benign "Never Share OTP" Discount</text>

    <!-- Merge arrows -->
    <line x1="616" y1="38" x2="660" y2="66" stroke="#475569" stroke-width="1.6" marker-end="url(#arr)"/>
    <line x1="616" y1="116" x2="660" y2="90" stroke="#475569" stroke-width="1.6" marker-end="url(#arr)"/>

    <!-- Box 4: Output -->
    <rect x="664" y="28" width="188" height="100" rx="8" fill="#0f172a"/>
    <text x="758" y="50" fill="#6ee7b7" font-size="10.5" font-weight="700" text-anchor="middle" font-family="Segoe UI, sans-serif">Explainable Output UI</text>
    <text x="758" y="68" fill="#f1f5f9" font-size="9" text-anchor="middle" font-family="Segoe UI, sans-serif">Verdict + Calibrated Risk %</text>
    <text x="758" y="83" fill="#f1f5f9" font-size="9" text-anchor="middle" font-family="Segoe UI, sans-serif">Highlighted Defanged Preview</text>
    <text x="758" y="98" fill="#f1f5f9" font-size="9" text-anchor="middle" font-family="Segoe UI, sans-serif">Plain-Language Cue Cards</text>
    <text x="758" y="114" fill="#94a3b8" font-size="8.2" text-anchor="middle" font-family="Segoe UI, sans-serif">100% Local · No External Calls</text>
  </svg>
  <div class="fig-cap">Figure 1. PhishGuard end-to-end offline architecture combining anti-shortcut normalization, semantic classification, and multilingual cue explanation.</div>
</div>

<h3>5.1 Four Evaluated Models</h3>
<ol>
  <li><strong>Model 01 &mdash; Multilingual Rule-Based Heuristic Baseline (<code>models/01_rule_based/</code>):</strong> Scores messages in [0, 1] across 8 weighted multilingual cue families (<em>suspicious/shortened link, OTP/PIN/password request, urgency/block threat, authority/KYC impersonation, prize/reward lure, fee/payment request, personal/NID info request, callback number</em>) and subtracts a <code>0.30</code> protective discount when legitimate safety disclaimers appear (e.g., <em>"never share OTP"</em>, <em>"কখনোই পিন বা ওটিপি শেয়ার করবেন না"</em>, <em>"PIN kauke diben na"</em>). Reused as PhishGuard's explainability layer.</li>
  <li><strong>Model 02 &mdash; Word + Char (3&ndash;5) N-gram TF-IDF + Logistic Regression (<code>models/02_tfidf_logreg/</code>):</strong> Combines sublinear word unigrams/bigrams (preserving Bangla Unicode and placeholder tokens, 40k features) with character 3&ndash;5grams (60k features, resilient to Banglish spelling variants) using class-weighted Logistic Regression with validation-tuned regularization <code>C &isin; {{0.5, 1.0, 2.0, 4.0}}</code>.</li>
  <li><strong>Model 03 &mdash; XLM-RoBERTa-base (<code>models/03_xlm_roberta/</code>) [10]:</strong> 278M-parameter SentencePiece multilingual transformer pretrained on 100 languages including Bangla and English. Fine-tuned in PyTorch FP16 on an NVIDIA RTX 2060 (6 GB VRAM) with <code>max_length=128</code>, effective batch size 32 (<code>batch_size=16, grad_accum=2</code>), AdamW (<code>lr=3e-5</code>, linear warmup 10%), class-weighted Cross-Entropy loss (clamped &le; 3.0), and 3 epochs (5 epochs for small RQ2). Freezing only the pretrained embedding table (leaving all 12 transformer layers + head = 85.6M params trainable) prevented Windows WDDM VRAM paging and preserved multilingual embedding alignment across unseen domains.</li>
  <li><strong>Model 04 &mdash; MuRIL-base-cased (<code>models/04_muril/</code>) [11]:</strong> Google's 237M-parameter South Asian transformer pretrained on 17 Indian/Bangla languages plus transliterated (Romanized) and code-mixed text, trained under the exact same FP16 protocol (85.6M trainable params) for an apples-to-apples comparison against XLM-RoBERTa.</li>
</ol>
<p>
  <strong>FPR-Guarded Threshold Selection:</strong> Motivated by Timko and Rahman [1], every model's classification threshold is tuned strictly on its validation split to maximize F1 subject to <code>val_FPR &le; 0.05</code>, never touching test data.
</p>

<!-- ==================== SECTION 6 ==================== -->
<h2>6. Experimental Results &amp; Analysis (RQ1&ndash;RQ4)</h2>

<h3>6.1 Master 4-Model Comparison</h3>
<table>
  <thead>
    <tr>
      <th>RQ &amp; Evaluation Test Set</th>
      <th class="center">Rule-Based<br />F1 / Rec / FPR</th>
      <th class="center">TF-IDF + LogReg<br />F1 / Rec / FPR</th>
      <th class="center">XLM-RoBERTa<br />F1 / Rec / FPR</th>
      <th class="center">MuRIL<br />F1 / Rec / FPR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>RQ1</strong> (Human &rarr; AI): <code>ai_gen_all_1200</code></td>
      <td class="center">0.8148 / 81.4% / 20.0%</td>
      <td class="center">0.8489 / 91.8% / 26.6%</td>
      <td class="center best">0.8559 / 98.1% / 33.7%</td>
      <td class="center">0.8419 / 98.6% / 38.5%</td>
    </tr>
    <tr>
      <td><strong>RQ1</strong> (Human &rarr; AI): <code>ai_gen_test</code> (unseen)</td>
      <td class="center">0.7925 / 80.8% / 25.0%</td>
      <td class="center best">0.8822 / 99.0% / 27.6%</td>
      <td class="center">0.8631 / 100% / 34.4%</td>
      <td class="center">0.8287 / 100% / 44.8%</td>
    </tr>
    <tr>
      <td><strong>RQ2</strong> (AI &rarr; Human): <code>human_test</code> (n=3,017)</td>
      <td class="center">0.3926 / 25.0% / 1.1%</td>
      <td class="center best">0.8194 / 86.6% / 11.9%</td>
      <td class="center">0.7194 / 87.1% / 26.4%</td>
      <td class="center">0.5993 / 80.5% / 42.2%</td>
    </tr>
    <tr>
      <td><strong>RQ3</strong> (Mixed &rarr; Unseen): <code>mendeley_unseen</code></td>
      <td class="center">0.3499 / 21.4% / 0.1%</td>
      <td class="center">0.7626 / 63.3% / 0.3%</td>
      <td class="center best">0.8083 / 89.7% / 3.2%</td>
      <td class="center">0.6252 / 66.5% / 4.6%</td>
    </tr>
    <tr>
      <td><strong>RQ3</strong> (Mixed &rarr; Unseen): <code>exais_ham</code> FPR</td>
      <td class="center best">FPR = 0.8%</td>
      <td class="center">FPR = 5.8%</td>
      <td class="center">FPR = 17.6%</td>
      <td class="center">FPR = 13.8%</td>
    </tr>
    <tr>
      <td><strong>RQ3</strong> (Mixed &rarr; Unseen): <code>ai_gen_test</code></td>
      <td class="center">0.8198 / 75.5% / 9.4%</td>
      <td class="center">0.9856 / 99.0% / 2.1%</td>
      <td class="center best">0.9952 / 99.0% / 0.0%</td>
      <td class="center">0.9833 / 99.0% / 2.6%</td>
    </tr>
    <tr>
      <td><strong>RQ4</strong> (Paired Orig.): <code>rq4_human_paired</code></td>
      <td class="center">0.5192 / 38.6% / 11.1%</td>
      <td class="center">0.9502 / 91.0% / 0.5%</td>
      <td class="center best">0.9881 / 98.6% / 1.1%</td>
      <td class="center">0.9763 / 98.1% / 3.2%</td>
    </tr>
    <tr>
      <td><strong>RQ4</strong> (AI-Paraphrased): <code>ai_paraphrased</code></td>
      <td class="center">0.7139 / 60.0% / 9.0%</td>
      <td class="center">0.9198 / 92.9% / 10.0%</td>
      <td class="center best">0.9522 / 99.5% / 10.5%</td>
      <td class="center">0.9385 / 98.1% / 12.1%</td>
    </tr>
    <tr>
      <td><strong>RQ4</strong> (In-Domain): <code>human_test</code> (n=3,017)</td>
      <td class="center">0.4380 / 40.1% / 20.6%</td>
      <td class="center">0.9695 / 95.9% / 0.9%</td>
      <td class="center best">0.9858 / 99.4% / 1.1%</td>
      <td class="center">0.9739 / 99.5% / 2.3%</td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="{fig1}" alt="RQ1 to RQ4 F1 Comparison" />
  <div class="fig-cap">Figure 2. Cross-origin and generalization F1 score comparison across all four models on RQ1&ndash;RQ4 benchmarks.</div>
</div>

<h3>6.2 Direct Answers to RQ1&ndash;RQ4</h3>
<ul>
  <li><strong>RQ1 (Human &rarr; AI): High recall, severe hard-negative FPR without mixed training.</strong> Models trained solely on human SMS catch 91.8%&ndash;98.6% of AI-generated phishing (XLM-RoBERTa 98.1% recall, 0.940 AUC; MuRIL 98.6% recall, 0.941 AUC), yet fail severely on legitimate AI transactional alerts: FPR on <code>ai_legit_normal</code> is near zero (0.0%&ndash;1.3%), whereas FPR on <code>ai_legit_hard</code> explodes to <strong>45.5% (TF-IDF), 57.1% (XLM-R), and 65.2% (MuRIL)</strong>. Including AI examples with hard negatives in mixed training (RQ3/RQ4) immediately collapses unseen-scenario AI FPR to <strong>0.0%&ndash;2.1%</strong> while reaching <strong>0.9952 F1</strong>.</li>
  <li><strong>RQ2 (AI &rarr; Human): Synthetic-only training is insufficient for deep transformers.</strong> Trained on only 600 synthetic messages, character-ngram <code>02_tfidf_logreg</code> transfers best (0.8194 F1, 11.9% FPR, 0.917 AUC), outperforming XLM-RoBERTa (0.7194 F1, 26.4% FPR) and MuRIL (0.5993 F1, 42.2% FPR). Synthetic data alone cannot replace diverse real human benign SMS, motivating mixed-origin training.</li>
  <li><strong>RQ3 (Mixed &rarr; Unseen Dataset): XLM-RoBERTa achieves strong cross-dataset smishing recall (+26.4 pts over TF-IDF).</strong> Evaluated on 5,310 completely unseen Mendeley messages, XLM-RoBERTa reaches <strong>89.7% recall, 0.8083 F1, 3.19% FPR, and 0.9860 ROC-AUC</strong>, whereas TF-IDF misses 36.7% of unseen UK/US smishing (63.3% recall, 0.7626 F1) and MuRIL drops to 66.5% recall (0.6252 F1, reflecting its South Asian specialization). On unseen Nigerian colloquial benign SMS (<code>exais_ham</code>), TF-IDF stays more conservative (5.8% FPR) than XLM-RoBERTa (17.6%), highlighting a clear recall-vs-domain-shift calibration trade-off.</li>
  <li><strong>RQ4 (Mixed &rarr; AI-Paraphrased): Semantic transformers resist paraphrase evasion (99.5% recall), but promo FPR rises.</strong> Comparing the exact 400 paired human messages before and after AI paraphrasing, XLM-RoBERTa actually maintains <strong>99.52% recall (catching 209 of 210 paraphrased scams, 0.9522 F1, 0.9899 AUC)</strong>, beating MuRIL (0.9385 F1), TF-IDF (0.9198 F1), and Rule-Based (0.7139 F1). However, rewriting commercial promotions into polished AI prose raises overall benign FPR from 1.05% to 10.53% (0.0% on English <code>ham</code>, 8.0% on <code>normal</code>, but <strong>30.0% on paraphrased <code>promo</code></strong>).</li>
</ul>

<h3>6.3 False Positive Rate Deep-Dive &amp; Per-Language Performance</h3>

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th class="num">RQ1: AI Hard Neg.<br />(n=336)</th>
      <th class="num">RQ1: AI Normal<br />(n=240)</th>
      <th class="num">RQ4 Human:<br /><code>ham</code> / <code>normal</code> / <code>promo</code></th>
      <th class="num">RQ4 Paraphrased:<br /><code>ham</code> / <code>normal</code> / <code>promo</code></th>
      <th class="num">RQ3 ExAIS:<br /><code>ham</code> / <code>telco_spam</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>01_rule_based</code></td>
      <td class="num">24.1%</td>
      <td class="num">14.2%</td>
      <td class="num">1.4% / 10.3% / <span style="color:#b91c1c;font-weight:700;">51.7%</span></td>
      <td class="num">2.0% / 12.0% / 10.0%</td>
      <td class="num">0.8% / 2.3%</td>
    </tr>
    <tr>
      <td><code>02_tfidf_logreg</code></td>
      <td class="num warn-cell">45.5%</td>
      <td class="num best">0.0%</td>
      <td class="num">0.0% / 2.0% / 0.9%</td>
      <td class="num">0.0% / 11.0% / 20.0%</td>
      <td class="num">5.8% / 8.6%</td>
    </tr>
    <tr>
      <td><code>03_xlm_roberta</code></td>
      <td class="num warn-cell">57.1%</td>
      <td class="num">0.8%</td>
      <td class="num best">0.3% / 1.4% / 1.7%</td>
      <td class="num">0.0% / 8.0% / 30.0%</td>
      <td class="num">17.6% / 32.2%</td>
    </tr>
    <tr>
      <td><code>04_muril</code></td>
      <td class="num warn-cell">65.2%</td>
      <td class="num">1.3%</td>
      <td class="num">0.4% / 4.3% / 2.4%</td>
      <td class="num">0.0% / 8.0% / 37.5%</td>
      <td class="num">13.8% / 29.0%</td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="{fig2}" alt="FPR Tradeoff Comparison" />
  <div class="fig-cap">Figure 3. False Positive Rate across hard-negative AI, unseen Mendeley/ExAIS, and paired RQ4 benign slices (dashed line = 5% target FPR guard).</div>
</div>

<table>
  <thead>
    <tr>
      <th>RQ4 Mixed Model</th>
      <th class="center">Bangla (<code>bn</code>)<br />Human / Paraphrased</th>
      <th class="center">Banglish<br />Human / Paraphrased</th>
      <th class="center">Code-Mixed<br />Human / Paraphrased</th>
      <th class="center">English (<code>en</code>)<br />Human / Paraphrased</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>01_rule_based</code> (F1)</td>
      <td class="center">0.3548 / 0.8108</td>
      <td class="center">0.4088 / 0.7164</td>
      <td class="center">0.4957 / 0.7949</td>
      <td class="center">0.4706 / 0.6119</td>
    </tr>
    <tr>
      <td><code>02_tfidf_logreg</code> (F1)</td>
      <td class="center">0.9682 / 0.9873</td>
      <td class="center">0.9794 / 0.8750</td>
      <td class="center best">0.9878 / 0.8736</td>
      <td class="center">0.9510 / 0.9326</td>
    </tr>
    <tr>
      <td><code>03_xlm_roberta</code> (F1)</td>
      <td class="center best">0.9957 / 0.9877</td>
      <td class="center best">0.9912 / 0.9412</td>
      <td class="center">0.9838 / <strong>0.9070</strong></td>
      <td class="center best">0.9774 / 0.9626</td>
    </tr>
    <tr>
      <td><code>04_muril</code> (F1)</td>
      <td class="center">0.9810 / 0.9877</td>
      <td class="center">0.9742 / 0.8916</td>
      <td class="center">0.9779 / <strong>0.9070</strong></td>
      <td class="center">0.9660 / 0.9524</td>
    </tr>
    <tr>
      <td><code>03_xlm_roberta</code> (FPR)</td>
      <td class="center best">0.29% / 2.86%</td>
      <td class="center best">0.68% / 14.29%</td>
      <td class="center">1.93% / 20.00%</td>
      <td class="center">1.16% / 8.24%</td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="{fig3}" alt="Per-language F1 breakdown" />
  <div class="fig-cap">Figure 4. Multilingual F1 comparison by language and script across in-domain human SMS (left) and RQ4 AI-paraphrased SMS (right).</div>
</div>

<div class="figure">
  <img src="{fig4}" alt="ROC Curves RQ3 and RQ4" />
  <div class="fig-cap">Figure 5. ROC curves on the 100% unseen Mendeley smishing corpus (RQ3, AUC = 0.986) and AI-paraphrased multilingual test set (RQ4, AUC = 0.990).</div>
</div>

<h3>6.4 Qualitative Error Analysis (RQ4 XLM-RoBERTa)</h3>
<p>
  Inspecting XLM-RoBERTa's errors on the 400-message <code>ai_paraphrased_test</code> set (only <strong>1 False Negative</strong> and 20 False Positives) reveals why certain edge cases remain inherently challenging without sender metadata:
</p>
<table>
  <thead>
    <tr>
      <th style="width:13%;">Type</th>
      <th style="width:14%;">Slice / Prob</th>
      <th style="width:45%;">Actual Paraphrased Message (Defanged)</th>
      <th style="width:28%;">Root Cause</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>False Negative (only 1/210)</strong></td>
      <td><code>code_mixed</code><br /><code>smish</code><br />p = 0.437</td>
      <td class="bn-sample">গুরুত্বপূর্ণ বিজ্ঞপ্তি: NovaTech ID-র প্রকৃত মালিকের সাথে অবিলম্বে যোগাযোগ করা প্রয়োজন। এই অ্যাকাউন্টটি আপনার হলে গোপন বার্তাটি দেখতে...</td>
      <td>Subtle curiosity lure with no link, OTP demand, or payment cue; sits just below the 0.74 threshold.</td>
    </tr>
    <tr>
      <td><strong>False Positive</strong></td>
      <td><code>bn</code> / <code>normal</code><br />p = 0.979</td>
      <td class="bn-sample">সম্মানিত শিক্ষার্থী, পূর্বের জরিমানা ও বকেয়াসহ আজ পর্যন্ত আপনার মোট ২০,৫০০ টাকা টিউশন ফি অপরিশোধিত রয়েছে। অতিরিক্ত বিলম্ব মাশুল এড়াতে...</td>
      <td>Legitimate tuition overdue notice mirrors scam urgency + fee-payment phrasing without sender verification.</td>
    </tr>
    <tr>
      <td><strong>False Positive</strong></td>
      <td><code>banglish</code> / <code>normal</code><br />p = 0.982</td>
      <td class="bn-sample">Doya kore 01000-778899 mobile banking nombore 200 taka transfer kore din.</td>
      <td>Direct P2P money-transfer request is textually indistinguishable from friend-impersonation scams without contact context.</td>
    </tr>
    <tr>
      <td><strong>False Positive</strong></td>
      <td><code>banglish</code> / <code>promo</code><br />p = 0.807</td>
      <td class="bn-sample">Desh Biman Bahinir 89 BAFA course e officer cadet hishebe abedon grohon cholche. Niyog bigyopti dekhte visit korun: hxxps://career...</td>
      <td>Recruitment announcement with an external URL resembles fake job-offer smishing once paraphrased cleanly.</td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 7 ==================== -->
<h2>7. PhishGuard Explainable Prototype Implementation</h2>
<p>
  We implemented a complete local prototype in <code>app/server.py</code> (FastAPI + Uvicorn) and <code>app/static/index.html</code> backed by the unified inference engine in <code>src/inference/predictor.py</code>. Users launch the server with a single click via <code>start_phishguard.bat</code> / <code>Launch PhishGuard.lnk</code> and open <code>http://127.0.0.1:8000</code>.
</p>
<ul>
  <li><strong>Paste-and-Analyze Interface:</strong> Accepts Bangla, Banglish, Code-Mixed, or English SMS and returns a verdict banner, risk meter, detected script, inference latency, safe defanged message preview with <strong>inline highlighted suspicious spans</strong>, and plain-language cue cards.</li>
  <li><strong>Live 4-Model Comparator &amp; Benchmark Viewer:</strong> Supports switching between XLM-RoBERTa (default), MuRIL, TF-IDF + LogReg, and Rule-Based models, running all four side-by-side on any pasted text, and inspecting the verified RQ1&ndash;RQ4 charts and tables in a dedicated Benchmarks tab.</li>
  <li><strong>Zero External Lookups:</strong> Loads checkpoints strictly offline (<code>HF_HUB_OFFLINE=1</code>), automatically defangs all URLs, and never fetches external pages.</li>
</ul>

<table>
  <thead>
    <tr>
      <th>End-to-End Smoke Test Case</th>
      <th>Expected</th>
      <th>XLM-R Risk &amp; Verdict</th>
      <th class="num">Latency</th>
      <th>4-Model Agreement &amp; Key Cues</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Bangla MFS OTP/Suspension Scam</td>
      <td>Scam</td>
      <td class="best">100.0% &mdash; Scam</td>
      <td class="num">338 ms*</td>
      <td>4/4 Scam &middot; <code>suspicious_link, otp_pin_request, urgency, impersonation</code></td>
    </tr>
    <tr>
      <td>Banglish Account-Block KYC Scam</td>
      <td>Scam</td>
      <td class="best">100.0% &mdash; Scam</td>
      <td class="num">35.9 ms</td>
      <td>4/4 Scam &middot; <code>suspicious_link, urgency, impersonation</code></td>
    </tr>
    <tr>
      <td>Code-Mixed Bank Card Hold Scam</td>
      <td>Scam</td>
      <td class="best">100.0% &mdash; Scam</td>
      <td class="num">13.2 ms</td>
      <td>4/4 Scam &middot; <code>suspicious_link, otp_pin_request, urgency, personal_info</code></td>
    </tr>
    <tr>
      <td>English Fluent Paraphrased Scam</td>
      <td>Scam</td>
      <td class="best">100.0% &mdash; Scam</td>
      <td class="num">12.4 ms</td>
      <td>XLM-R / MuRIL / TF-IDF Scam; <strong>Rule missed (0.16)</strong> &middot; <code>suspicious_link</code></td>
    </tr>
    <tr>
      <td>Legitimate Bangla OTP Alert (Hard Neg.)</td>
      <td>Legit</td>
      <td class="best">0.1% &mdash; Legitimate</td>
      <td class="num">12.0 ms</td>
      <td>4/4 Legit &middot; Protective <em>"never share OTP/PIN"</em> signal detected</td>
    </tr>
    <tr>
      <td>Legitimate English Delivery Update</td>
      <td>Legit</td>
      <td class="best">0.1% &mdash; Legitimate</td>
      <td class="num">26.0 ms</td>
      <td>4/4 Legit &middot; No suspicious cues triggered</td>
    </tr>
  </tbody>
</table>
<p style="font-size:8.3pt; color:#64748b; margin-top:-6px;">*First inference includes CUDA warm-up; steady-state RTX 2060 latency is 12&ndash;36 ms per message.</p>

<!-- ==================== SECTION 8 ==================== -->
<h2>8. Ethics, Privacy, Limitations &amp; Future Work</h2>
<p>
  <strong>Ethics &amp; Safety Compliance:</strong> No real user credentials are collected or logged, no links are resolved or opened, and all synthetic phishing examples strictly use fictional organizations, placeholder numbers, and defanged <code>.invalid</code>/<code>.example</code> domains. The UI displays an explicit awareness disclaimer clarifying that a <em>Legitimate</em> label does not guarantee absolute safety.
</p>
<p>
  <strong>Limitations &amp; Future Work:</strong>
</p>
<ol>
  <li><strong>Promotional &amp; Out-of-Region Calibration:</strong> While XLM-RoBERTa achieves 1.08% FPR on in-domain human SMS and 3.19% on unseen Mendeley, its FPR rises on AI-paraphrased commercial promotions (30.0%) and colloquial Nigerian benign SMS (17.6%). Future work should apply temperature scaling, include diverse legitimate promotional paraphrases in training, and evaluate hybrid transformer + lexical ensembles.</li>
  <li><strong>Missing Sender &amp; Thread Context:</strong> Text-only models cannot distinguish an unknown attacker's fee demand from a known university's genuine tuition notice or a family member's P2P transfer request. Integrating sender-ID verification and contact-list familiarity would substantially cut remaining false positives.</li>
  <li><strong>Mobile Deployment:</strong> Quantizing our fine-tuned XLM-RoBERTa checkpoint (INT8/ONNX) or distilling into a compact multilingual student model would enable private on-device Android SMS screening.</li>
</ol>

<!-- ==================== SECTION 9 ==================== -->
<h2>9. Conclusion</h2>
<p>
  PhishGuard demonstrates that combining leak-free template-grouped splitting, hard-negative synthetic augmentation, fine-tuned multilingual transformers (<strong>XLM-RoBERTa</strong>), and plain-language multilingual cue explanation substantially closes the gaps in existing smishing research. Our experiments prove that human-only detectors suffer severe false positives on modern benign alerts (45%&ndash;65% hard-negative FPR in RQ1), synthetic-only training cannot replace real human SMS (RQ2), mixed-origin XLM-RoBERTa generalizes strongly to completely unseen smishing corpora (89.7% recall on Mendeley in RQ3), and fluent AI paraphrasing fails to evade our mixed-origin detector (99.5% recall across Bangla, Banglish, Code-Mixed, and English in RQ4). All code, leak-free datasets, evaluation artifacts, and the offline interactive prototype are packaged reproducibly inside the <code>PhishGuard</code> repository.
</p>

<h2>References</h2>
<div class="refs">
  <p>[1] D. Timko and M. L. Rahman, &ldquo;Commercial anti-smishing tools and their comparative effectiveness against modern threats,&rdquo; in <em>Proc. 16th ACM Conf. Security and Privacy in Wireless and Mobile Networks (WiSec &rsquo;23)</em>, Guildford, UK, 2023, doi: 10.1145/3558482.3590173.</p>
  <p>[2] M. L. Rahman, D. Timko, H. Wali, and A. Neupane, &ldquo;Users really do respond to smishing,&rdquo; in <em>Proc. ACM Conf. Data and Application Security and Privacy (CODASPY)</em>, 2023, arXiv:2212.13312.</p>
  <p>[3] G. Sonowal and K. S. Kuppusamy, &ldquo;SmiDCA: An anti-smishing model with machine learning approach,&rdquo; <em>The Computer Journal</em>, vol. 61, no. 8, pp. 1143&ndash;1157, 2018, doi: 10.1093/comjnl/bxy039.</p>
  <p>[4] O. N. Akande et al., &ldquo;SMSPROTECT: An automatic smishing detection mobile application,&rdquo; <em>ICT Express</em>, vol. 9, pp. 168&ndash;176, 2023, doi: 10.1016/j.icte.2022.05.009.</p>
  <p>[5] S. Mishra and D. Soni, &ldquo;DSmishSMS&mdash;A system to detect smishing SMS,&rdquo; <em>Neural Computing and Applications</em>, vol. 35, pp. 4975&ndash;4992, 2023, doi: 10.1007/s00521-021-06305-y. (Dataset: Mendeley Data, doi: 10.17632/f45bkkt8pr.1).</p>
  <p>[6] S. Mishra and D. Soni, &ldquo;Smishing Detector: A security model to detect smishing through SMS content analysis and URL behavior analysis,&rdquo; <em>Future Generation Computer Systems</em>, vol. 108, pp. 803&ndash;815, 2020, doi: 10.1016/j.future.2020.03.021.</p>
  <p>[7] T. A. Almeida, J. M. G. Hidalgo, and A. Yamakami, &ldquo;Contributions to the study of SMS spam filtering: New collection and results,&rdquo; in <em>Proc. 11th ACM Symp. Document Engineering (DocEng &rsquo;11)</em>, 2011, pp. 259&ndash;262.</p>
  <p>[8] S. Islam, &ldquo;Bengali SMS Smishing Dataset (SmishDetect-LLM),&rdquo; Hugging Face Datasets (MIT License), <code>shariul-islam/bengali-sms-smishing-dataset</code>.</p>
  <p>[9] O. Abayomi-Alli et al., &ldquo;ExAIS_SMS: An indigenous SMS spam dataset,&rdquo; GitHub (Apache 2.0), <code>AbayomiAlli/SMS-Spam-Dataset</code>.</p>
  <p>[10] A. Conneau et al., &ldquo;Unsupervised cross-lingual representation learning at scale (XLM-R),&rdquo; in <em>Proc. 58th Annual Meeting of the ACL</em>, 2020, pp. 8440&ndash;8451.</p>
  <p>[11] S. Khanuja et al., &ldquo;MuRIL: Multilingual Representations for Indian Languages,&rdquo; arXiv:2103.10730, 2021.</p>
</div>

</body>
</html>
"""


def main():
    html = build_html()
    TMP_HTML.write_text(html, encoding="utf-8")
    browser = find_browser()
    print(f"Rendering PDF with: {browser}")
    file_url = TMP_HTML.resolve().as_uri()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not OUT_PDF.exists():
        print("STDERR:", res.stderr)
        raise RuntimeError(f"PDF rendering failed (code={res.returncode})")
    TMP_HTML.unlink(missing_ok=True)
    print(f"SUCCESS: Wrote {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
