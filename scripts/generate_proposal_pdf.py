"""Generate a comprehensive, judge-ready Project Proposal PDF (PROJECT_PROPOSAL.pdf).

Includes:
- Executive Summary & Elevator Pitch
- Global AMI Mortality & "Time is Muscle" Clinical Urgency (WHO/AHA stats)
- Prior Solutions & Competitive Landscape
- Proposed Multi-Tier Hybrid Architecture (Hardware + Software)
- Signal Processing & Zero-Leakage AI Pipeline
- Verified Experimental Results (PTB-XL Fold 10) with embedded figures
- Hardware Architecture, TinyML Profiling, and Itemized BOM Cost (USD & EGP)
- Safety, Regulatory (IEC 60601-1 / HIL), and Future Roadmap
"""

import subprocess
from pathlib import Path


def build_proposal_pdf() -> None:
    root = Path(__file__).resolve().parent.parent
    fig_filter = (root / "reports" / "figures" / "filter_comparison.png").as_uri()
    fig_comp = (root / "reports" / "figures" / "multi_tier_hybrid_comparison.png").as_uri()
    fig_roc = (root / "reports" / "figures" / "cnn_1d_ptbxl_roc_curve.png").as_uri()
    fig_cam = (root / "reports" / "figures" / "xai_gradcam_ami_explanation.png").as_uri()

    html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<title>Project Proposal - Wearable AI-Based AMI Detection</title>
<style>
  @page {{
    size: A4;
    margin: 14mm 15mm;
    @bottom-center {{
      content: "Wearable AI-Based AMI Detection | Project Proposal";
      font-size: 9px;
      color: #718096;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', Tahoma, Arial, sans-serif;
    line-height: 1.58;
    color: #1a202c;
    margin: 0;
    padding: 0;
    direction: rtl;
    font-size: 12.5px;
  }}
  .cover-banner {{
    background: linear-gradient(135deg, #0f2942 0%, #1a4971 60%, #2b6cb0 100%);
    color: #ffffff;
    padding: 26px 28px;
    border-radius: 10px;
    margin-bottom: 18px;
  }}
  .cover-badge {{
    display: inline-block;
    background: rgba(255,255,255,0.18);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 0.4px;
    margin-bottom: 10px;
  }}
  .cover-banner h1 {{
    margin: 0 0 8px 0;
    font-size: 22px;
    color: #ffffff;
    border: none;
    padding: 0;
  }}
  .cover-banner .subtitle {{
    font-size: 13.5px;
    color: #e2e8f0;
    margin: 0 0 14px 0;
  }}
  .kpi-grid {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    margin-top: 12px;
  }}
  .kpi-card {{
    flex: 1;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 8px;
    padding: 10px;
    text-align: center;
  }}
  .kpi-val {{
    font-size: 18px;
    font-weight: bold;
    color: #63b3ed;
    direction: ltr;
  }}
  .kpi-lbl {{
    font-size: 10.5px;
    color: #edf2f7;
    margin-top: 2px;
  }}

  h2 {{
    color: #1a365d;
    font-size: 16px;
    border-bottom: 2px solid #3182ce;
    padding-bottom: 4px;
    margin-top: 20px;
    margin-bottom: 10px;
    page-break-after: avoid;
  }}
  h3 {{
    color: #2b6cb0;
    font-size: 13.5px;
    margin-top: 12px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }}
  p {{ margin: 6px 0; }}
  ul, ol {{ margin: 6px 0; padding-right: 20px; }}
  li {{ margin-bottom: 4px; }}

  .alert-box {{
    background: #ebf8ff;
    border-right: 4px solid #3182ce;
    padding: 10px 14px;
    border-radius: 0 6px 6px 0;
    margin: 10px 0;
  }}
  .warn-box {{
    background: #fff5f5;
    border-right: 4px solid #e53e3e;
    padding: 10px 14px;
    border-radius: 0 6px 6px 0;
    margin: 10px 0;
    color: #742a2a;
  }}
  .success-box {{
    background: #f0fff4;
    border-right: 4px solid #38a169;
    padding: 10px 14px;
    border-radius: 0 6px 6px 0;
    margin: 10px 0;
    color: #22543d;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 11px;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #cbd5e0;
    padding: 6px 8px;
    text-align: center;
  }}
  th {{
    background-color: #1a365d;
    color: #ffffff;
    font-weight: bold;
  }}
  tr:nth-child(even) {{ background-color: #f7fafc; }}
  .highlight-row {{
    background-color: #ebf8ff !important;
    font-weight: bold;
  }}

  .stat-row {{
    display: flex;
    gap: 10px;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
  .stat-box {{
    flex: 1;
    border: 1px solid #cbd5e0;
    border-top: 3px solid #e53e3e;
    border-radius: 6px;
    padding: 10px;
    text-align: center;
    background: #ffffff;
  }}
  .stat-num {{
    font-size: 18px;
    font-weight: bold;
    color: #c53030;
  }}
  .stat-desc {{
    font-size: 11px;
    color: #4a5568;
    margin-top: 3px;
  }}

  .flow-container {{
    background: #f8fafc;
    border: 1px solid #cbd5e0;
    border-radius: 8px;
    padding: 14px;
    margin: 10px 0 14px 0;
    page-break-inside: avoid;
  }}
  .flow-step {{
    background: #ffffff;
    border: 1.5px solid #3182ce;
    border-radius: 6px;
    padding: 8px 12px;
    text-align: center;
    margin: 0 auto;
    max-width: 92%;
  }}
  .flow-step strong {{ color: #1a365d; }}
  .flow-arrow {{
    text-align: center;
    color: #3182ce;
    font-weight: bold;
    font-size: 14px;
    line-height: 1.2;
    margin: 3px 0;
  }}
  .flow-branches {{
    display: flex;
    gap: 8px;
    margin: 6px 0;
  }}
  .branch-card {{
    flex: 1;
    border-radius: 6px;
    padding: 8px;
    text-align: center;
    font-size: 11px;
  }}
  .branch-green {{ background: #f0fff4; border: 1.5px solid #38a169; color: #22543d; }}
  .branch-yellow {{ background: #fffff0; border: 1.5px solid #d69e2e; color: #744210; }}
  .branch-red {{ background: #fff5f5; border: 1.5px solid #e53e3e; color: #742a2a; }}
  .hw-pipeline {{
    display: flex;
    align-items: stretch;
    gap: 6px;
    margin: 10px 0 14px 0;
    page-break-inside: avoid;
  }}
  .hw-node {{
    flex: 1;
    background: #f8fafc;
    border: 1.5px solid #2b6cb0;
    border-radius: 6px;
    padding: 8px 6px;
    text-align: center;
    font-size: 10.5px;
  }}
  .hw-node strong {{ display: block; color: #1a365d; margin-bottom: 3px; font-size: 11px; }}
  .hw-arrow {{
    display: flex;
    align-items: center;
    color: #2b6cb0;
    font-weight: bold;
    font-size: 16px;
  }}

  .fig-grid {{
    display: flex;
    gap: 12px;
    margin: 12px 0;
    page-break-inside: avoid;
  }}
  .fig-card {{
    flex: 1;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px;
    text-align: center;
    background: #ffffff;
  }}
  .fig-card img {{
    max-width: 100%;
    height: auto;
    border-radius: 4px;
  }}
  .fig-caption {{
    font-size: 10.5px;
    color: #4a5568;
    margin-top: 5px;
  }}
  .page-break {{ page-break-before: always; }}
  code {{
    background: #edf2f7;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: Consolas, monospace;
    direction: ltr;
    display: inline-block;
    font-size: 11px;
  }}
</style>
</head>
<body>

<div class="cover-banner">
  <div class="cover-badge">مقترح مشروع بحثي وهندسي | Biomedical AI &amp; Wearable Hardware Proposal</div>
  <h1>نظام ذكي قابل للارتداء للكشف المبكر عن الجلطة القلبية الحادة (AMI)</h1>
  <p class="subtitle">Wearable AI-Assisted Acute Myocardial Infarction (AMI) Detection System Using Multi-Tier Edge Deep Learning &amp; Multi-Position ECG</p>
  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-val">89.9%</div>
      <div class="kpi-lbl">حساسية اكتشاف الجلطة (3-Lead)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">96.0%</div>
      <div class="kpi-lbl">دقة استبعاد السليم (Hybrid)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">589 KB</div>
      <div class="kpi-lbl">حجم النموذج على الشريحة (INT8)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">10.3 ms</div>
      <div class="kpi-lbl">زمن التحليل الفوري</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">~$22</div>
      <div class="kpi-lbl">التكلفة المتوقعة للإنتاج (BOM)</div>
    </div>
  </div>
</div>

<h2>1. الفكرة العامة والملخص التنفيذي (Executive Summary)</h2>
<p>
يقدم هذا المشروع <strong>سواراً/ساعة يد ذكية طبية مدعومة بالذكاء الاصطناعي (Edge-AI)</strong> تهدف إلى حل واحدة من أخطر الأزمات الصحية عالمياً: <strong>التأخر القاتل في اكتشاف احتشاء عضلة القلب الحاد (الجلطة القلبية - AMI) خارج المستشفى</strong>.
</p>
<p>
بينما تكتفي الساعات الذكية التجارية الحالية برصد اضطراب نبض الأذين (AFib) فقط وتفشل في رصد الجلطات، يدمج نظامنا بين <strong>معالجة الإشارات الطبية الخالية من إزاحة الطور (Zero-Phase DSP)</strong>، و<strong>شبكة تعلم عميق مضغوطة (1D-CNN TinyML)</strong>، و<strong>بروتوكول هجين ذكي متعدد المراحل (Multi-Tier Protocol)</strong> يبدأ بالمعصم وينتقل للصدر خلال 15 ثانية فقط عند الاشتباه، ليحقق دقة تقارب أجهزة المستشفيات الـ 12 سلكاً بتكلفة تصنيع لا تتجاوز <strong>22 دولاراً</strong>.
</p>

<h2>2. المشكلة السريرية وأرقام الوفيات العالمية (Clinical Problem &amp; Mortality)</h2>
<p>
تُعد أمراض القلب والأوعية الدموية السبب الأول للوفاة على مستوى العالم، ويمثل احتشاء عضلة القلب الحاد (الجلطة القلبية) التحدي الزمني الأخطر فيها، حيث تحكم القاعدة الطبية الشهيرة: <strong>"الوقت هو عضلة القلب" (Time is Muscle)</strong>.
</p>

<div class="stat-row">
  <div class="stat-box">
    <div class="stat-num">9.5 مليون</div>
    <div class="stat-desc">وفاة سنوياً بسبب أمراض نقص تروية القلب عالمياً (~16% من كل الوفيات - WHO)</div>
  </div>
  <div class="stat-box">
    <div class="stat-num">~50%</div>
    <div class="stat-desc">من وفيات الجلطة القلبية تحدث <strong>خارج المستشفى</strong> خلال الساعة الأولى قبل وصول الإسعاف</div>
  </div>
  <div class="stat-box">
    <div class="stat-num">20 دقيقة</div>
    <div class="stat-desc">فقط تكفي لبدء موت خلايا عضلة القلب بشكل دائم بعد انسداد الشريان التاجي</div>
  </div>
  <div class="stat-box">
    <div class="stat-num">+7.5%</div>
    <div class="stat-desc">زيادة في معدل الوفيات خلال عام لكل <strong>30 دقيقة تأخير</strong> في فتح الشريان</div>
  </div>
</div>

<div class="warn-box">
  <strong>جوهر المشكلة (Pre-Hospital Delay):</strong> تشير الدراسات السريرية إلى أن <strong>30% إلى 35% فقط</strong> من مرضى الجلطات يصلون إلى المستشفى خلال "الساعة الذهبية" الأولى (Golden Hour)، بسبب إنكار الأعراض أو الخلط بينها وبين عسر الهضم أو الإجهاد، مما يؤدي إلى سكتة قلبية مفاجئة قبل تلقي الرعاية.
</div>

<h3>كيف يقلل مشروعنا من هذه الوفيات؟</h3>
<ul>
  <li><strong>كسر حاجز التأخير والإنكار:</strong> تحويل الشك الشخصي إلى تنبيه رقمي موضوعي خلال 30 ثانية عبر قياس فوري من المعصم، مما يدفع المريض لطلب الطوارئ فوراً داخل "الساعة الذهبية".</li>
  <li><strong>مراقبة مستمرة في الخلفية:</strong> رصد تدهور النبض والتروية أثناء الراحة عبر حساسات PPG و IMU دون إرهاق المستخدم.</li>
  <li><strong>إتاحة الفرز الطبي في الدول النامية والمناطق النائية:</strong> توفير أداة فرز أولية منخفضة التكلفة للأشخاص الأكثر عرضة للخطر (مرضى السكري، الضغط، وكبار السن).</li>
</ul>

<h2>3. الحلول السابقة ومقارنتها بمشروعنا (Literature &amp; Competitive Landscape)</h2>
<p>
لا توجد تقنية حالية تجمع بين قابلية الارتداء اليومي، انخفاض التكلفة، والقدرة على اكتشاف الجلطات القلبية بموثوقية سريرية:
</p>

<table>
  <thead>
    <tr>
      <th>الحل / التقنية</th>
      <th>عدد القنوات (Leads)</th>
      <th>الهدف السريري</th>
      <th>نقاط القوة</th>
      <th>نقاط الضعف والقيود</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>جهاز تخطيط المستشفى (12-Lead ECG)</strong></td>
      <td>12 قناة (10 أقطاب)</td>
      <td>تشخيص شامل لكل الجلطات</td>
      <td>المعيار الذهبي الطبي (حساسية ~87-90%)</td>
      <td>ثابت بالمستشفى، غالي الثمن، يحتاج فنياً، لا ينقذ المريض قبل الوصول</td>
    </tr>
    <tr>
      <td><strong>الساعات التجارية (Apple / Samsung Watch)</strong></td>
      <td>قناة واحدة (Lead I)</td>
      <td>رصد الرجفان الأذيني (AFib) فقط</td>
      <td>مريحة وسهلة الاستخدام اليومي</td>
      <td>غير مصممة للجلطات؛ القناة الواحدة تفوت ~30-36% من جلطات الجدار السفلي والأمامي؛ باهظة الثمن ($400+)</td>
    </tr>
    <tr>
      <td><strong>أبحاث إعادة بناء القنوات (IEEE TBME 2026 / ACS WATCH)</strong></td>
      <td>2-3 أقطاب / أوضاع متعددة</td>
      <td>أبحاث الكشف عن الجلطة (AMI)</td>
      <td>أثبتت علمياً إمكانية رصد الجلطات بساعات ذكية أو أساور</td>
      <td>معظمها نماذج بحثية مغلقة أو ثقيلة حسابياً ولا تراعي تشغيل TinyML محلياً</td>
    </tr>
    <tr class="highlight-row">
      <td><strong>مشروعنا (Multi-Tier Hybrid Wearable)</strong></td>
      <td>نظام هجين (1 إلى 3 قنوات)</td>
      <td>رصد مبكر للجلطة الحادة (AMI)</td>
      <td>حساسية تصل إلى <strong>89.9%</strong>، إنذار كاذب <strong>4-5%</strong>، يعمل محلياً بـ <strong>589 KB</strong>، وتكلفة ~$22</td>
      <td>نموذج أولي بحثي يحتاج اختباراً سريرياً مستقبلياً (Prospective Clinical Trial)</td>
    </tr>
  </tbody>
</table>

<div class="page-break"></div>

<h2>4. الحل المقترح والابتكار الهندسي (Proposed Multi-Tier Solution)</h2>
<p>
ابتكرنا <strong>هندسة قرار هجينة من 4 طبقات (Multi-Tier Architecture)</strong> تحل المعضلة الفيزيائية للقلب؛ فالساعة على المعصم ترى الجدار الجانبي للقلب فقط (Lead I)، بينما تحتاج جلطات الجدار الأمامي والسفلي إلى زوايا إضافية. نظامنا يوازن بين راحة المعصم ودقة الصدر:
</p>

<div class="flow-container">
  <div class="flow-step">
    <strong>الطبقة 1: المراقبة الصامتة (Passive Background Gating)</strong><br>
    حساس الحركة <code>IMU</code> (تأكد من السكون) + حساس النبض <code>PPG</code> (رصد أي هبوط أو اضطراب نبضي)
  </div>
  <div class="flow-arrow">&#x25BC; <span style="font-size:10.5px; color:#4a5568;">(عند رصد اضطراب أو شعور المريض بألم في الصدر)</span></div>
  <div class="flow-step">
    <strong>الطبقة 2: فحص المعصم السريع (Wrist Screening — Lead I, 30s)</strong><br>
    فلترة <code>Zero-Phase (0.5–40 Hz)</code> + تحليل شبكة <code>1D-CNN</code>
  </div>
  <div class="flow-arrow">&#x25BC;</div>
  <div class="flow-branches">
    <div class="branch-card branch-green">
      <strong>p &lt; 0.20 (المنطقة الخضراء)</strong><br>
      سليم مؤكد (Confirmed Normal)<br>
      <em>80.2% من الحالات تُحسم هنا فوراً</em>
    </div>
    <div class="branch-card branch-yellow">
      <strong>0.20 &le; p &le; 0.65 (منطقة الشك)</strong><br>
      اشتباه غير محسوم (Ambiguous)<br>
      <em>19.8% فقط يتطلب تأكيد الصدر &darr;</em>
    </div>
    <div class="branch-card branch-red">
      <strong>p &gt; 0.65 (المنطقة الحمراء)</strong><br>
      خطر جلطة مرتفع (High-Risk AMI)<br>
      <em>إنذار طوارئ فوري</em>
    </div>
  </div>
  <div class="flow-arrow">&#x25BC; <span style="font-size:10.5px; color:#744210;">(لحالات منطقة الشك فقط)</span></div>
  <div class="flow-step" style="border-color:#d69e2e; background:#fffff0;">
    <strong>الطبقة 3: تأكيد الصدر السريع (15s Chest Touch — V2)</strong><br>
    وضع ظهر الساعة على منتصف الصدر لمدة 15 ثانية لتشغيل نموذج الـ <code>3-Lead (I, II, V2)</code>
  </div>
  <div class="flow-arrow">&#x25BC;</div>
  <div class="flow-step" style="border-color:#38a169; background:#f0fff4;">
    <strong>الطبقة 4: القرار النهائي بالعتبة الطبية (Threshold = 0.30)</strong><br>
    النتيجة: حساسية <strong>83.4%</strong> (هجين) إلى <strong>89.9%</strong> (3-Lead) مع نوعية <strong>94.8% – 96.0%</strong>
  </div>
</div>

<h3>الابتكار في معالجة الإشارة (Signal Processing Integrity)</h3>
<ul>
  <li><strong>فلترة خالية من تشويه الطور (Zero-Phase Butterworth Filtering):</strong> الفلاتر التقليدية تُحدث إزاحة زمنية (Phase Delay) تشوّه نقطة <code>J-point</code> وقطعة <code>ST-segment</code> مما يخلق إشارات جلطة كاذبة. استخدام <code>scipy.signal.filtfilt</code> (0.5–40 Hz) يحافظ على <code>θ(ω) = 0</code> ويحمي الشكل الحقيقي لنبضة القلب.</li>
  <li><strong>منع تسرب بيانات المرضى (Strict Zero-Leakage Protocol):</strong> تم عزل المرضى بالكامل عند التقسيم (Folds 1–8 للتدريب، 9 للتحقق، 10 للاختبار) وتطبيق التطبيع الإحصائي (Standardization) على التدريب فقط، لضمان أن الذكاء الاصطناعي يتعلم مرض الجلطة وليس بصمة قلب المريض.</li>
</ul>

<h2>5. ما أنجزناه فعلياً والنتائج التجريبية المؤكدة (Verified Results)</h2>
<p>
تم بناء واختبار كامل خط الأنابيب البرمجي (Pipeline) واجتياز <strong>48 اختباراً آلياً (Pytest Unit Tests)</strong>، ثم تدريب النماذج وتقييمها على بيانات <strong>PTB-XL v1.0.3 الحقيقية</strong> (21,799 سجل من 18,869 مريضاً)، وتم اختبارها على <strong>1,369 فحصاً مستقلاً تماماً في Fold 10</strong> (415 حالة جلطة AMI و 954 حالة طبيعية):
</p>

<table>
  <thead>
    <tr>
      <th>التكوين والاستراتيجية المختبرة</th>
      <th>AUROC</th>
      <th>الحساسية (Sensitivity)</th>
      <th>النوعية (Specificity)</th>
      <th>الإنذارات الكاذبة (FPR)</th>
      <th>الجلطات المكتشفة (من 415)</th>
      <th>الجلطات المفقودة (FN)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>مستشفى 12-قناة (Random Forest Baseline)</strong></td>
      <td>0.9264</td>
      <td>78.55%</td>
      <td>90.15%</td>
      <td>9.85%</td>
      <td>326</td>
      <td>89</td>
    </tr>
    <tr>
      <td><strong>مستشفى 12-قناة (1D-CNN Gold Standard)</strong></td>
      <td><strong>0.9816</strong></td>
      <td>87.23%</td>
      <td>96.75%</td>
      <td>3.25%</td>
      <td>362</td>
      <td>53</td>
    </tr>
    <tr>
      <td><strong>ساعة يد Lead I فقط (Threshold = 0.50)</strong></td>
      <td>0.9267</td>
      <td>71.33%</td>
      <td>96.96%</td>
      <td>3.04%</td>
      <td>296</td>
      <td>119</td>
    </tr>
    <tr>
      <td><strong>ساعة يد Lead I فقط (Threshold = 0.30)</strong></td>
      <td>0.9267</td>
      <td>80.72%</td>
      <td>89.83%</td>
      <td>10.17%</td>
      <td>335</td>
      <td>80</td>
    </tr>
    <tr class="highlight-row">
      <td><strong>النظام الهجين المتتابع (Wrist &rarr; Chest V2)</strong></td>
      <td><strong>0.9495</strong></td>
      <td><strong>83.37%</strong></td>
      <td><strong>96.02%</strong></td>
      <td><strong>3.98%</strong></td>
      <td><strong>346</strong></td>
      <td><strong>69</strong></td>
    </tr>
    <tr>
      <td><strong>نظام 3-قنوات (I, II, V2 @ Threshold = 0.50)</strong></td>
      <td>0.9793</td>
      <td>84.10%</td>
      <td><strong>98.22%</strong></td>
      <td><strong>1.78%</strong></td>
      <td>349</td>
      <td>66</td>
    </tr>
    <tr class="highlight-row">
      <td><strong>نظام 3-قنوات + عتبة طبية (Threshold = 0.30)</strong></td>
      <td><strong>0.9793</strong></td>
      <td><strong>89.88%</strong></td>
      <td><strong>94.76%</strong></td>
      <td><strong>5.24%</strong></td>
      <td><strong>373</strong></td>
      <td><strong>42 فقط</strong></td>
    </tr>
  </tbody>
</table>

<div class="success-box">
  <strong>إنجاز التجربة للعرض أمام المحكمين:</strong>
  في النظام الهجين المتتابع، تم حسم <strong>80.2% من الحالات (1,098 شخصاً)</strong> مباشرة من المعصم دون الحاجة لتحريك الساعة، وتم تصعيد <strong>19.8% فقط</strong> لفحص الصدر السريع (15 ثانية)، مما رفع الحساسية إلى 83.4% مع إبقاء الإنذارات الكاذبة عند 4.0% فقط. وعند تشغيل بروتوكول الـ 3-Leads بعتبة طبية (0.30)، قفزت الحساسية إلى <strong>89.9%</strong> متفوقة على نموذج الـ 12-Lead الافتراضي (87.2%)!
</div>

<div class="fig-grid">
  <div class="fig-card">
    <img src="{fig_comp}" alt="Multi-Tier Strategy Comparison">
    <div class="fig-caption">شكل (1): مقارنة الأداء الفعلي للاستراتيجيات الخمس على بيانات الاختبار المستقلة (Fold 10).</div>
  </div>
  <div class="fig-card">
    <img src="{fig_filter}" alt="Zero-Phase Filter Comparison">
    <div class="fig-caption">شكل (2): الحفاظ على شكل موجة القلب ونقطة J-point عبر فلترة Zero-Phase (0.5–40 Hz).</div>
  </div>
</div>

<div class="page-break"></div>

<h2>6. تفاصيل الهاردوير والتشغيل المدمج (Hardware &amp; Edge-AI Architecture)</h2>
<p>
تم تصميم السوفت وير ليتوافق مباشرة مع عتاد مدمج منخفض الطاقة يمكن تصنيعه في شكل إسورة معصم:
</p>

<h3>أولاً: كفاءة الذكاء الاصطناعي المدمج (TinyML Benchmark)</h3>
<ul>
  <li><strong>معمارية الشبكة:</strong> 4 مراحل تلافيفية (<code>Conv1D</code> + <code>BatchNorm</code> + <code>AdaptiveAvgPool</code>) بوزن إجمالي <strong>603,361 معامل (Parameters)</strong>.</li>
  <li><strong>الحجم الفعلي:</strong> <code>2.30 MB</code> بدقة FP32، وينكمش بعد التكميم (INT8 Quantization) إلى <strong><code>589 KB</code> فقط</strong> (يناسب الذاكرة الداخلية للمتحكمات الدقيقة).</li>
  <li><strong>زمن الاستدلال (Inference Latency):</strong> <strong><code>10.33 ms</code></strong> فقط لتحليل تسجيل 10 ثوانٍ، مما يعني استجابة لحظية واستهلاك بطارية ضئيل جداً.</li>
</ul>

<h3>ثانياً: مسار الإشارة والمكونات الإلكترونية (Hardware Data Path)</h3>
<div class="hw-pipeline">
  <div class="hw-node">
    <strong>1. الأقطاب والحساسات</strong>
    أقطاب جافة <code>316L</code> (المعصم + الإطار) + حساس <code>MAX30102</code> (PPG) + <code>IMU</code>
  </div>
  <div class="hw-arrow">&larr;</div>
  <div class="hw-node">
    <strong>2. الواجهة التناظرية (AFE)</strong>
    شريحة <code>MAX30001</code> أو <code>ADS1292R</code> (دقة 24-bit وعزل ضوضاء)
  </div>
  <div class="hw-arrow">&larr;</div>
  <div class="hw-node">
    <strong>3. المعالج الذكي (MCU)</strong>
    <code>ESP32-S3</code> عبر <code>SPI @ 100Hz</code> + فلترة وتشغيل <code>TFLite INT8 (589 KB)</code>
  </div>
  <div class="hw-arrow">&larr;</div>
  <div class="hw-node">
    <strong>4. التنبيه والتطبيق</strong>
    إرسال عبر <code>BLE 5.0</code> لتطبيق الهاتف + تنبيه طوارئ فوري
  </div>
</div>

<h3>ثالثاً: التكلفة المتوقعة للهاردوير (Bill of Materials - BOM Estimate)</h3>
<table>
  <thead>
    <tr>
      <th>المكوّن الإلكتروني (Component)</th>
      <th>الوظيفة</th>
      <th>تكلفة النموذج الأولي (Prototype Unit)</th>
      <th>تكلفة الإنتاج الكمي (Custom PCB / 1k+ Units)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>ESP32-S3-WROOM-1 (N16R8)</strong></td>
      <td>المعالج الرئيسي (Dual-Core + Vector DSP + BLE 5.0 + 8MB PSRAM)</td>
      <td>$6.00 (~300 ج.م)</td>
      <td>$3.50 (~175 ج.م)</td>
    </tr>
    <tr>
      <td><strong>MAX30001 أو ADS1292R</strong></td>
      <td>شريحة استشعار القلب الطبية فائقة التوفير (ECG AFE 18-24 bit)</td>
      <td>$18.00 – $25.00 (~1,100 ج.م)</td>
      <td>$9.50 – $10.50 (~500 ج.م)</td>
    </tr>
    <tr>
      <td><strong>MAX30102 Sensor</strong></td>
      <td>مستشعر النبض الضوئي والأكسجين (PPG) للمراقبة الخلفية</td>
      <td>$3.00 (~150 ج.م)</td>
      <td>$1.80 (~90 ج.م)</td>
    </tr>
    <tr>
      <td><strong>IMU (MPU6050 / BMA400)</strong></td>
      <td>حساس التسارع والحركة لمنع ضوضاء الحركة (Motion Gating)</td>
      <td>$2.50 (~125 ج.م)</td>
      <td>$1.20 (~60 ج.م)</td>
    </tr>
    <tr>
      <td><strong>Electrodes + LiPo Battery + Enclosure + PCB</strong></td>
      <td>أقطاب ستانلس ستيل 316L جافة، بطارية 250mAh، دائرة شحن، وتغليف</td>
      <td>$15.00 (~750 ج.م)</td>
      <td>$6.00 (~300 ج.م)</td>
    </tr>
    <tr class="highlight-row">
      <td colspan="2"><strong>إجمالي التكلفة التقديرية للجهاز الواحد (Total Estimated Cost)</strong></td>
      <td><strong>~$45 – $52 USD (~2,425 ج.م)</strong></td>
      <td><strong>~$22.00 USD (~1,125 ج.م)</strong></td>
    </tr>
  </tbody>
</table>

<h2>7. الأمان الطبي والمعايير الهندسية (Safety, Regulatory &amp; HIL Testing)</h2>
<div class="alert-box">
  <ul>
    <li><strong>العزل الكهربائي (IEC 60601-1 Compliance):</strong> يعمل الجهاز ببطارية LiPo منخفضة الجهد (3.7V) مع عزل كامل عن أي مصدر تيار متردد (Mains Isolation) لضمان أمان المريض 100%.</li>
    <li><strong>اختبار Hardware-in-the-Loop (HIL):</strong> قبل توصيل أي إنسان بالدائرة، يتم حقن إشارات اختبارات Fold 10 رقمياً عبر DAC للتحقق من تطابق دقة الهاردوير مع دقة السوفت وير.</li>
    <li><strong>إخلاء المسؤولية السريري:</strong> النظام مصنف كأداة <strong>دعم قرار وإنذار مبكر (Screening &amp; Decision Support)</strong> لتوجيه المريض للطوارئ، ولا يغني عن التشخيص الطبي الرسمي في المستشفى.</li>
  </ul>
</div>

<h2>8. خطة التطوير المستقبلية (Future Roadmap &amp; Patent Potential)</h2>
<ol>
  <li><strong>نموذج الدمج العميق عالي التردد (Phase 6.5 - 500 Hz Hybrid Fusion):</strong> دمج مخرجات الـ 1D-ResNet مع نموذج GBDT يستخرج خصائص نقطة الـ <code>J-point</code> وارتفاع <code>ST</code> بدقة 500 Hz لرفع الحساسية فوق 93%.</li>
  <li><strong>اختبار مقاومة الضوضاء (MIT-BIH NSTDB Stress Testing):</strong> حقن ضوضاء حركة العضلات والأقطاب لاختبار متانة السوار أثناء الحركة اليومية.</li>
  <li><strong>إعادة بناء الـ 12 قناة من المعصم (Lead-to-Lead Synthesis):</strong> استخدام شبكات توليدية لتقدير قنوات الصدر المفقودة من قطبي المعصم، وهو مسار واعد للنشر العلمي وبراءات الاختراع.</li>
</ol>

<div class="fig-grid" style="margin-top: 14px;">
  <div class="fig-card" style="max-width: 55%; margin: 0 auto;">
    <img src="{fig_roc}" alt="ROC Curve">
    <div class="fig-caption">شكل (3): منحنى الأداء العام (ROC Curve) للنموذج المرجعي على قاعدة بيانات PTB-XL.</div>
  </div>
</div>

<div class="page-break"></div>

<h2>9. الملخص البحثي (Abstract)</h2>
<div class="alert-box">
  <p>
  <strong>الملخص (Abstract):</strong> تمثل أمراض نقص تروية القلب المسبب الأول للوفاة عالمياً (~9.5 مليون وفاة سنوياً)، وتحدث نحو 50% من وفيات الجلطة القلبية الحادة (AMI) خارج المستشفى خلال الساعة الذهبية الأولى قبل تلقي الرعاية. ورغم انتشار الساعات الذكية، فإنها تقتصر على رصد اضطراب نبض الأذين (AFib) بقناة واحدة (Lead I) مما يفوّت ~29–36% من جلطات الجدار السفلي والأمامي للقلب.
  </p>
  <p>
  يقدم هذا المشروع <strong>نظاماً ذكياً قابلاً للارتداء (Edge-AI Wearable)</strong> يدمج بين: (1) معالجة إشارات خالية من تشويه الطور (Zero-Phase Butterworth 0.5–40 Hz) لحماية نقطة <code>J-point</code> وقطعة <code>ST</code>، (2) شبكة <code>1D-CNN</code> مضغوطة (<code>589 KB</code> بعد التكميم INT8 بزمن استدلال <code>10.3 ms</code>) مناسبة لمعالج <code>ESP32-S3</code> وحساس <code>MAX30001</code>، و(3) بروتوكول قرار هجين متعدد الطبقات يكتفي بالمعصم في <strong>80.2%</strong> من الحالات ويطلب لمس الصدر لمدة 15 ثانية في <strong>19.8%</strong> فقط. على بيانات الاختبار المستقلة <code>PTB-XL Fold 10</code> (1,369 فحصاً، Zero Patient Leakage)، حقق النظام الهجين حساسية <strong>83.4%</strong> ونوعية <strong>96.0%</strong> (<code>AUROC = 0.9495</code>)، بينما وصل تكوين الـ 3 قنوات بالعتبة الطبية (0.30) إلى حساسية <strong>89.9%</strong> ونوعية <strong>94.8%</strong> بتكلفة تصنيع تقديرية لا تتجاوز <strong>~$22</strong>.
  </p>
</div>

<h2>10. ملف المشروع الاستثماري والمستهدفون (Portfolio &amp; Target Users)</h2>
<h3>أولاً: من هم المستخدمون المستهدفون (Target Users &amp; Market Segments)؟</h3>
<table>
  <thead>
    <tr>
      <th>الشريحة المستهدفة (Segment)</th>
      <th>الوصف الدقيق</th>
      <th>الاحتياج المباشر والقيمة المقدمة</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1. المرضى ذوو الخطورة العالية (High-Risk B2C)</strong></td>
      <td>مرضى السكري، ارتفاع ضغط الدم، الكوليسترول، المدخنون، ومن أصيبوا بجلطة سابقة (أو لديهم تاريخ عائلي).</td>
      <td>مراقبة استباقية في المنزل وطمأنينة فورية خلال 30 ثانية عند الشعور بأي ألم صدري، وكسر حاجز التردد في طلب الإسعاف.</td>
    </tr>
    <tr>
      <td><strong>2. كبار السن ومن يعيشون بمفردهم</strong></td>
      <td>الأشخاص فوق سن 55 عاماً في الرعاية المنزلية.</td>
      <td>إرسال تنبيه طوارئ آلي عبر تطبيق الهاتف للأبناء أو الطبيب المتابع مع إرفاق رسم القلب المسجل وموقع المريض (GPS).</td>
    </tr>
    <tr>
      <td><strong>3. العيادات والمستشفيات النائية (B2B Telemedicine)</strong></td>
      <td>مراكز الرعاية الأولية، القوافل الطبية، وشركات التأمين الصحي.</td>
      <td>أداة فرز (Triage) منخفضة التكلفة (~$22) لفرز حالات آلام الصدر الحرجة قبل تحويلها لمراكز القسطرة القلبية.</td>
    </tr>
  </tbody>
</table>

<h3>ثانياً: مصفوفة المشكلة والحل (Problem vs. Solution Framing)</h3>
<table>
  <thead>
    <tr>
      <th>أوجه القصور في الوضع الحالي (The Problem)</th>
      <th>الحل المبتكر في مشروعنا (Our Solution)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>تأخر المريض عن المستشفى في الساعة الذهبية الأولى بسبب إنكار الأعراض (50% من الوفيات تحدث قبل الوصول).</td>
      <td>فحص فوري خلال 30 ثانية من المعصم يحوّل الشك إلى مؤشر رقمي واضح يدفع لطلب الطوارئ فوراً.</td>
    </tr>
    <tr>
      <td>الساعات الذكية الحالية ($400+) تقيس قناة واحدة (Lead I) للرجفان الأذيني فقط وتفوّت جلطات الجدار السفلي والأمامي.</td>
      <td>بروتوكول هجين ذكي: المعصم أولاً، ولمس الصدر 15 ثانية عند الشك لتغطية 3 زوايا للقلب بحساسية تصل إلى <strong>89.9%</strong>.</td>
    </tr>
    <tr>
      <td>الفلاتر التقليدية تشوّه شكل موجة <code>ST</code>، والنماذج العميقة ثقيلة وتحتاج اتصالاً دائماً بالسحابة.</td>
      <td>فلترة <code>Zero-Phase</code> تحفظ المورفولوجيا الطبية، ونموذج <code>INT8 (589 KB)</code> يعمل محلياً على <code>ESP32-S3</code> في <code>10.3 ms</code> بدون إنترنت.</td>
    </tr>
  </tbody>
</table>

<h2>11. تفاصيل تهم لجنة التحكيم والمستثمرين (Investor &amp; Judge Package)</h2>
<div class="stat-row">
  <div class="stat-box" style="border-top-color:#2b6cb0;">
    <div class="stat-num" style="color:#2b6cb0;">~$22</div>
    <div class="stat-desc">تكلفة التصنيع الكمي للوحدة (BOM)</div>
  </div>
  <div class="stat-box" style="border-top-color:#38a169;">
    <div class="stat-num" style="color:#38a169;">$45 – $55</div>
    <div class="stat-desc">السعر التجاري المستهدف (اقتصادي وأرخص 7x من Apple Watch)</div>
  </div>
  <div class="stat-box" style="border-top-color:#3182ce;">
    <div class="stat-num" style="color:#3182ce;">~48%</div>
    <div class="stat-desc">هامش الربح الإجمالي الواقعي للعتاد (Gross Margin)</div>
  </div>
  <div class="stat-box" style="border-top-color:#805ad5;">
    <div class="stat-num" style="color:#805ad5;">B2C + B2B</div>
    <div class="stat-desc">نموذج ربح مزدوج (بيع الجهاز + اشتراك متابعة طبية)</div>
  </div>
</div>

<ul>
  <li><strong>نموذج العمل ومصادر الدخل (Business Model):</strong>
    (1) هامش ربح معتدل وعادل من بيع الإسورة الذكية بسعر اقتصادي يناسب الأسواق النامية ($45–$55) لتعظيم الانتشار،
    (2) اشتراك شهري رمزي (SaaS Freemium) للمتابعة السحابية، أرشفة تقارير الـ ECG، والتنبيه التلقائي للأطباء وأفراد العائلة،
    (3) شراكات B2B مع شركات التأمين الصحي ومستشفيات المتابعة عن بُعد (Remote Patient Monitoring).
  </li>
  <li><strong>الميزة التنافسية والحماية الفكرية (Competitive Moat):</strong>
    الجمع بين معالجة <code>Zero-Phase</code>، بروتوكول التصعيد الذكي (Wrist-to-Chest Tri-Zone)، ونموذج الـ <code>TinyML</code> المضغوط مع إمكانية تسجيل براءة اختراع في <strong>إعادة بناء الـ 12 قناة من المعصم (Lead Synthesis)</strong>.
  </li>
  <li><strong>خطة طرح المنتج والاعتماد الطبي (Go-to-Market &amp; Regulatory):</strong>
    المرحلة 1: إطلاق نسخة بحثية/وقائية غير تشخيصية (Wellness &amp; Decision-Support) مع اختبارات <code>HIL</code>،
    المرحلة 2: شراكة مع مستشفى جامعي لإجراء تجربة سريرية استباقية (Prospective Clinical Validation) تمهيداً للحصول على اعتماد هيئة الدواء المصرية (EDA) و <code>CE / FDA Class IIa</code>.
  </li>
  <li><strong>أبرز أسئلة المحكمين وإجاباتها الحاسمة (Judge Q&amp;A):</strong>
    <ul>
      <li><em>س: هل يغني الجهاز عن تخطيط المستشفى؟</em> <strong>ج:</strong> لا، هو جهاز فرز وإنذار مبكر (Screening) ينقذ الساعة الذهبية ويوجه المريض فوراً للمستشفى.</li>
      <li><em>س: كيف تتغلبون على ضوضاء الحركة؟</em> <strong>ج:</strong> عبر بوابة <code>IMU</code> التي تمنع الفحص أثناء الحركة، وفلتر <code>Zero-Phase</code>، والقياس في وضع السكون لـ 30 ثانية.</li>
      <li><em>س: ما الدليل أن الذكاء الاصطناعي لم يحفظ بيانات المرضى؟</em> <strong>ج:</strong> تم عزل المرضى 100% في <code>Fold 10</code> المستقل تماماً (Zero Patient Leakage) واجتياز 48 اختبار وحدة آلي.</li>
    </ul>
  </li>
</ul>

<div class="page-break"></div>

<h2>12. التحديثات المتقدمة والتحقق المعملي (Phases 6, 6.5, 8 &amp; Edge Deployment)</h2>
<p>
تم استكمال كافة مراحل التطوير البرمجي المتقدمة واجتياز <strong>50/50 اختبار وحدة آلي (Pytest)</strong> بنجاح كامل على قاعدة بيانات <strong>PTB-XL</strong> الحقيقية (<code>500 Hz</code> و <code>100 Hz</code>):
</p>

<h3>أولاً: نتائج نموذج الـ 500 Hz Median Beat + الدمج الهجين (Phase 6 &amp; Phase 6.5 Hybrid Fusion)</h3>
<p>
تم استخراج <strong>149 خاصية طبية</strong> من الـ <code>Median Beat</code> عند تردد <code>500 Hz</code> (ارتفاع <code>J-point</code>، قطعة <code>ST40/60/80</code>، ميل الـ <code>ST</code>، ونسبة <code>T/R</code>) لـ 13,572 سجلاً، ثم دمجها مع مخرجات شبكة الـ <code>1D-CNN</code> العميقة:
</p>
<table>
  <thead>
    <tr>
      <th>التكوين (Configuration)</th>
      <th>GBDT 500Hz AUROC</th>
      <th>Hybrid Fusion AUROC</th>
      <th>حساسية الهجين (Th=0.50)</th>
      <th>نوعية الهجين (Th=0.50)</th>
      <th>أعلى حساسية بالدمج (Th=0.30)</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight-row">
      <td><strong>مستشفى 12-قناة (12-Lead Hybrid)</strong></td>
      <td>0.9605</td>
      <td><strong>0.9823</strong></td>
      <td>85.1% – 86.7%</td>
      <td><strong>97.4% – 97.9%</strong></td>
      <td><strong>92.3%</strong></td>
    </tr>
    <tr class="highlight-row">
      <td><strong>إسورة متطورة 3-قنوات (I, II, V2 Hybrid)</strong></td>
      <td>0.9538</td>
      <td><strong>0.9779</strong></td>
      <td><strong>85.1% – 85.5%</strong></td>
      <td><strong>97.8%</strong></td>
      <td><strong>90.8%</strong></td>
    </tr>
    <tr>
      <td><strong>ساعة يد قناة واحدة (Lead I Hybrid)</strong></td>
      <td>0.8963</td>
      <td>0.9249</td>
      <td><strong>77.1%</strong> (بدلاً من 71.3%)</td>
      <td>92.0% – 96.4%</td>
      <td><strong>83.1%</strong></td>
    </tr>
  </tbody>
</table>

<h3>ثانياً: اختبار مقاومة الضوضاء والتفسير الطبي (Phase 8: Noise Stress Test &amp; 1D Grad-CAM)</h3>
<table>
  <thead>
    <tr>
      <th>مستوى الضوضاء المضاف (حركة + عضلات + تيار)</th>
      <th>3-Lead AUROC</th>
      <th>Lead-I AUROC</th>
      <th>الدلالة الهندسية</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>Clean (بدون ضوضاء)</strong></td><td>0.9793</td><td>0.9267</td><td>المرجع القياسي في السكون</td></tr>
    <tr><td><strong>SNR = 20 dB (ضوضاء خفيفة)</strong></td><td>0.9790</td><td>0.9273</td><td>ثبات تام تقريباً بفضل فلتر Zero-Phase</td></tr>
    <tr><td><strong>SNR = 15 dB (ضوضاء متوسطة)</strong></td><td>0.9786</td><td>0.9244</td><td>أداء مستقر جداً</td></tr>
    <tr><td><strong>SNR = 10 dB (ضوضاء قوية)</strong></td><td>0.9763</td><td>0.9205</td><td>انخفاض طفيف أقل من 0.5% في AUROC</td></tr>
    <tr class="highlight-row"><td><strong>SNR = 5 dB (ضوضاء قصوى)</strong></td><td><strong>0.9711</strong></td><td><strong>0.9101</strong></td><td>صمود استثنائي مع تأكيد أهمية بوابة <code>IMU</code></td></tr>
  </tbody>
</table>

<div class="fig-grid">
  <div class="fig-card" style="max-width: 82%; margin: 0 auto;">
    <img src="{fig_cam}" alt="1D Grad-CAM XAI Explanation">
    <div class="fig-caption">شكل (4): خريطة التفسير الطبي <code>1D Grad-CAM</code> على سجل جلطة حقيقي من Fold 10 — تُظهر تركيز الذكاء الاصطناعي (اللون الأحمر) على مناطق الـ <code>QRS</code> وقطعة <code>ST-segment</code>.</div>
  </div>
</div>

<h3>ثالثاً: التصدير الفعلي للعتاد ومنصة العرض التفاعلية (Edge Export &amp; Live Demo UI)</h3>
<ul>
  <li><strong>تصدير نماذج الـ Edge:</strong> تم تصدير <code>TorchScript</code> وأوزان <code>INT8</code> مضغوطة (<code>533.2 KB</code> لقناة Lead I و <code>524.8 KB</code> للـ 3-Lead) بفارق دقة صفري (<code>parity_diff = 0.0</code>) جاهزة للرفع على <code>ESP32-S3</code>.</li>
  <li><strong>منصة العرض الحي (Live Demo Server):</strong> تم بناء واجهة ويب تفاعلية (<code>scripts/live_demo_server.py</code>) تعرض موجات رسم القلب وتشغّل التصنيف الهجين لحظياً بزمن <code>21.6 ms</code> للعرض أمام لجنة التحكيم.</li>
</ul>

</body>
</html>
"""

    def render_pdf(html_str: str, out_pdf_name: str, temp_name: str) -> None:
        html_path = root / temp_name
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_str)
        edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        pdf_out = root / out_pdf_name
        cmd = [
            edge_exe,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_out}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True)
        if html_path.exists():
            html_path.unlink()
        print(f"Generated: {pdf_out} ({pdf_out.stat().st_size:,} bytes)")

    # 1. Main Full Proposal (Original + New Sections)
    render_pdf(html, "PROJECT_PROPOSAL.pdf", "proposal_temp.html")

    # Extract shared <style> block for the other 2 PDFs
    style_block = html.split("<style>")[1].split("</style>")[0]
    new_sections_html = html.split("<h2>9. الملخص البحثي (Abstract)</h2>")[1].split("</body>")[0]
    new_sections_html = "<h2>1. الملخص البحثي (Abstract)</h2>" + new_sections_html.replace("<h2>10. ", "<h2>2. ").replace("<h2>11. ", "<h2>3. ")

    # 2. Comprehensive Executive Summary (PROJECT_SUMMARY.pdf)
    summary_html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<title>Project Executive Summary</title>
<style>{style_block}</style>
</head>
<body>
<div class="cover-banner" style="padding:18px 22px; margin-bottom:14px;">
  <div class="cover-badge">الملخص التنفيذي الشامل | Executive Summary</div>
  <h1 style="font-size:19px;">سوار ذكي بالذكاء الاصطناعي للكشف المبكر عن الجلطة القلبية الحادة (AMI)</h1>
  <p class="subtitle" style="margin-bottom:8px;">ملخص تنفيذي شامل: المشكلة، الحل، النتائج التجريبية المؤكدة، الهاردوير، والرؤية الاستثمارية</p>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-val">89.9%</div><div class="kpi-lbl">الحساسية (3-Lead)</div></div>
    <div class="kpi-card"><div class="kpi-val">96.0%</div><div class="kpi-lbl">النوعية (Hybrid)</div></div>
    <div class="kpi-card"><div class="kpi-val">589 KB</div><div class="kpi-lbl">حجم النموذج INT8</div></div>
    <div class="kpi-card"><div class="kpi-val">10.3 ms</div><div class="kpi-lbl">زمن الاستدلال</div></div>
    <div class="kpi-card"><div class="kpi-val">~$22</div><div class="kpi-lbl">تكلفة التصنيع BOM</div></div>
  </div>
</div>

<h2>1. الملخص والمشكلة (Abstract &amp; Problem)</h2>
<p>تتسبب أمراض نقص تروية القلب في <strong>9.5 مليون وفاة سنوياً</strong>، وتحدث <strong>~50%</strong> من وفيات الجلطة القلبية خارج المستشفى خلال الساعة الذهبية الأولى. الساعات الذكية الحالية ($400+) تركز على الرجفان الأذيني بقناة واحدة (Lead I) وتفوّت ~29–36% من الجلطات.</p>

<h2>2. الحل المبتكر والمستخدمون المستهدفون (Solution &amp; Target Users)</h2>
<ul>
  <li><strong>المستخدمون المستهدفون:</strong> مرضى القلب والسكري والضغط (B2C)، كبار السن، وعيادات الفرز الأولي وشركات التأمين (B2B).</li>
  <li><strong>الابتكار الهندسي (Multi-Tier Hybrid):</strong> مراقبة خلفية بـ <code>PPG+IMU</code> &larr; فحص معصم 30 ثانية (يحسم <strong>80.2%</strong> من الحالات) &larr; تصعيد 15 ثانية بلمس الصدر (<code>V2</code>) للـ <strong>19.8%</strong> المشتبهة &larr; فلترة <code>Zero-Phase</code> ونموذج <code>1D-CNN</code> بعتبة طبية <code>0.30</code>.</li>
</ul>

<h2>3. ملخص النتائج التجريبية على PTB-XL Fold 10 (1,369 فحصاً مستقلاً)</h2>
<table>
  <thead>
    <tr><th>الاستراتيجية</th><th>AUROC</th><th>الحساسية</th><th>النوعية</th><th>الإنذار الكاذب</th><th>ملاحظات</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>مستشفى 12-Lead (1D-CNN)</strong></td><td>0.9816</td><td>87.2%</td><td>96.8%</td><td>3.2%</td><td>الحد الأعلى السريري</td></tr>
    <tr><td><strong>ساعة يد Lead I (Th=0.50 / 0.30)</strong></td><td>0.9267</td><td>71.3% / 80.7%</td><td>97.0% / 89.8%</td><td>3.0% / 10.2%</td><td>فحص المعصم فقط</td></tr>
    <tr class="highlight-row"><td><strong>النظام الهجين (Wrist &rarr; Chest V2)</strong></td><td><strong>0.9495</strong></td><td><strong>83.4%</strong></td><td><strong>96.0%</strong></td><td><strong>4.0%</strong></td><td>توازن مثالي (80% معصم فقط)</td></tr>
    <tr class="highlight-row"><td><strong>تكوين 3-قنوات (Th=0.30)</strong></td><td><strong>0.9793</strong></td><td><strong>89.9%</strong></td><td><strong>94.8%</strong></td><td><strong>5.2%</strong></td><td>يتفوق في الحساسية على الـ 12-Lead</td></tr>
  </tbody>
</table>

<h2>4. العتاد والجدوى الاستثمارية (Hardware, BOM &amp; Business Model)</h2>
<ul>
  <li><strong>المكونات والـ TinyML:</strong> معالج <code>ESP32-S3</code> + حساس <code>MAX30001 / ADS1292R</code> + <code>MAX30102</code> + <code>IMU</code>، بحجم نموذج <code>589 KB (INT8)</code> وزمن <code>10.33 ms</code>.</li>
  <li><strong>اقتصاديات الوحدة:</strong> تكلفة النموذج الأولي <strong>~$45–$52</strong>، والإنتاج الكمي <strong>~$22</strong>، وسعر البيع المستهدف <strong>$45–$55</strong> (هامش ربح ~48%) + اشتراك متابعة سحابية <code>B2C/B2B</code>.</li>
  <li><strong>الأمان الطبي:</strong> عزل كامل ببطارية <code>3.7V</code> (<code>IEC 60601-1</code>)، اختبار <code>HIL</code> قبل التجارب البشرية، وتصنيف كأداة إنذار وفرز مبكر.</li>
</ul>
</body>
</html>"""
    render_pdf(summary_html, "PROJECT_SUMMARY.pdf", "summary_temp.html")

    # 3. Portfolio, Abstract, Target Users & Investor Highlights ONLY (INVESTOR_PITCH_HIGHLIGHTS.pdf)
    pitch_html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<title>Portfolio, Abstract & Investor Pitch</title>
<style>{style_block}</style>
</head>
<body>
<div class="cover-banner" style="padding:18px 22px; margin-bottom:14px;">
  <div class="cover-badge">بورتفوليو المشروع وملف المحكمين والمستثمرين | Portfolio &amp; Investor Pitch</div>
  <h1 style="font-size:19px;">نظام الكشف المبكر عن الجلطة القلبية الحادة (AMI) عبر إسورة ذكية</h1>
  <p class="subtitle" style="margin-bottom:0;">Abstract • Target Users • Problem &amp; Solution Framing • Business Model • Unit Economics • Judge Q&amp;A</p>
</div>
{new_sections_html}
</body>
</html>"""
    render_pdf(pitch_html, "INVESTOR_PITCH_HIGHLIGHTS.pdf", "pitch_temp.html")


if __name__ == "__main__":
    build_proposal_pdf()

