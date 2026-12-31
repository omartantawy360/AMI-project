# Ischa v4 — Pre-Hardware Master Checklist & Upgrade Plan

> **الغرض من الملف:** مرجع واحد شامل لكل الحاجات اللي نقدر نعملها ونخلّصها في المشروع **قبل ما الهاردوير يوصل** (الموقع، البريسنتيشن، التوثيق، ملفات المسابقات، وتجهيز الـ P2).  
> **مرجع الأرقام الرسمي (SSOT):** [`reports/metrics/metrics_manifest.json`](metrics/metrics_manifest.json) (`v4.1-conformal002`).  
> **خطة تطوير الموديل (v5):** [`reports/ISCHA_V5_MASTER_IMPROVEMENT_PLAN.md`](ISCHA_V5_MASTER_IMPROVEMENT_PLAN.md).

---

## 1. تعديلات وتنظيف الموقع (`web-v1/`)

### أ) أولويات عاجلة (تنظيف وتحديث المحتوى والروابط)
- [x] **إضافة رابط مباشر للبريسنتيشن في الـ Navbar ([EditorialNavbar.tsx](../web-v1/src/components/flagship/EditorialNavbar.tsx)):**
  - إضافة زر واضح `Keynote ↗` يفتح `/presentation` ورابط سريع لـ `Sandbox` (`#judge-sandbox`) في Desktop + Mobile drawer.
- [x] **تحديث أزرار البريسنتيشن في [FeatureAtlasSection.tsx](../web-v1/src/components/flagship/FeatureAtlasSection.tsx#L155-L185):**
  - تغيير النص إلى `Open Light Editorial Keynote (14 Beats · EN/AR) →` وتبديل الزر الثانوي إلى `Try 5-Case Judge Sandbox ↓` بعد أرشفة `presentation_ar_v4.html` داخل `archive/legacy_v1_v3/`.
- [x] **مراجعة شارة `V2` في [HeroRunway3D.tsx](../web-v1/src/components/flagship/HeroRunway3D.tsx#L20-L24):**
  - تم التحقق: `WRIST TO CHEST V2` تشير طبيًا إلى **قطب الصدر `Lead V2`** (وليس رقم الإصدار)، لذلك تُترك `V2` كما هي لصحة الوصف الطبي.
- [x] **إضافة SEO و Social Preview في [index.html](../web-v1/index.html):**
  - إضافة `meta description` + Open Graph (`og:title`, `og:description`, `og:image`, `twitter:card`) مع توليد صورة [`web-v1/public/og-image.png`](../web-v1/public/og-image.png) (`1200×630`) وتحديث `<title>` إلى `ischa v4 — CardioGuard Band`.
- [ ] **تحديث التوجيه في [vercel.json](../web-v1/vercel.json):**
  - إضافة rewrite لـ `/er-view` عند بناء صفحة مستقبل الطوارئ (بند 3 أدناه)، والتأكد من بقاء `/presentation` → `/presentation.html`.

### ب) توحيد الهوية البصرية والأداء
- [x] **توحيد اللوجو الرسمي (`// • ischa`) والـ Favicon (تم في `76b9a26`):**
  - توحيد `IschaLogo.tsx` و`EditorialNavbar.tsx` و`MonumentalFooter.tsx` و`favicon.svg`/`favicon.png` و`presentation.html` على نفس هندسة `BlueprintIntro.tsx` (`58×19 rx=9.5`, `rotate(-45)`, `#FF3B30`, `Space Grotesk 700`).
  - قرار تصميمي نهائي: الموقع يفضل Dark Precision (لـ 3D Bracelet وX-Ray) والبريسنتيشن تفضل Light Editorial (للبروجكتور).
- [ ] **مراجعة وزن الفيديو [ischa-intro.mp4](../web-v1/public/ischa-intro.mp4) (`5.15 MB`):**
  - تم التحقق أنه غير مستورد حالياً في `web-v1/src/` (يمكن حذفه أو أرشفته لاحقاً لتخفيف حجم الريبو والـ deploy).
- [x] **تنظيف الملفات المهملة (Dead Legacy Components):**
  - تم نقل 9 components غير مستوردة إلى `archive/legacy_v1_v3/web_components/` (`AccessEconomics`, `BenchmarkMonograph`, `DesignSystemSection`, `DossierModal`, `GoldenHourScrub`, `HardwareBlueprint`, `SafetyFooter`, `TacticalHud`, `TechnologyMonograph`).
  - تم الإبقاء على `HeroCinema.tsx` لأن `scripts/sync_manifest.py` يقرأه في الـ CI لفحص الأرقام.
  - تم خفض حجم CSS المجمع من `98.62 kB` إلى **`88.94 kB`** مع نجاح `npm run build` و`pytest`.
- [ ] **فحص Responsive & Mobile (`390×844` + `768×1024`):**
  - اختبار التمرير (`HeroRunway3D`، `JudgeSandboxSection`، `GradCamViewer`، و`FeatureAtlasSection`) على شاشات الموبايل والتابلت.

---

## 2. تحسينات البريسنتيشن (`web-v1/public/presentation.html`)

- [ ] **استكمال الترجمة العربية (`EN / AR`) الكاملة:**
  - حالياً يوجد `22` عنصر فقط عليها `data-i18n`؛ عند التحويل للعربية تبقى نصوص الكروت الداخلية (03، 05، 06، 07، 08B، 09B، 10، 11، 12)، جدول الـ `Q&A Drawer`، ومودال الـ `5 Limitations` بالإنجليزي.
  - المطلوب: تغطية ترجمة عربية سليمة لكل العناوين + الأوصاف الأساسية + الـ Q&A مع إبقاء المصطلحات والرموز الطبية (`LAD`, `RCA`, `LCx`, `ST60`, `HL7 FHIR`, `AUROC`, `FPR`) بالإنجليزي و`dir="ltr"`.
- [ ] **ضبط اتجاه الـ Morph والـ Opening Animation:**
  - التأكد من أن Slide 01 يفتح بسلاسة في المتصفحات العادية بدون أي تأخير، وتجربة النقر السريع `01 → 02 → 01 → 08A → 08B → 09A → 09B`.
  - مراجعة مسح الـ QR داخل **Slide 11** بكاميرا موبايل حقيقية للتأكد أن `ischa.er_handoff.v1` يُقرأ من شاشة بروجكتور أو لابتوب.
- [ ] **توحيد عدّاد الشرائح وإظهار أزرار تنقل اختيارية:**
  - إضافة أسهم صغيرة شفافة (`‹ ›`) للتحكم بالماوس/التاتش لمن يستخدم الآيباد أو اللابتوب بدون كيبورد، مع إبقاء الشكل المينيمال نظيفاً.
  - إخفاء/تخفيف hint `Press →` في `08A` و`09A` عند العرض التقديمي أو جعله clickable للانتقال مباشرة.
- [ ] **إضافة نسخة Offline / PDF Backup من البريسنتيشن:**
  - تصدير نسخة PDF ثابتة (14 صفحة) احتياطية ليوم التحكيم لو حصلت أي مشكلة في الإنترنت أو الخطوط (`Google Fonts` + `GSAP CDN`).
  - أو عمل fallback/bundle محلي لـ `gsap.min.js` و`qrcode.min.js` داخل `web-v1/public/presentation-assets/` حتى تعمل البريسنتيشن **100% أوفلاين بدون إنترنت**!
- [ ] **تحديث الـ Presenter HUD (`Press P`):**
  - ترجمة/تنقيح الـ speaker cues لتعكس تصميم الـ 14 Beat الحالي، وإضافة مؤشر إجمالي للوقت المقترح لكل سلايد داخل عرض الـ 3 دقائق.
- [ ] **تحديث `BEATS[0]` وملف `scripts/sync_manifest.py`:**
  - التأكد من أن جميع الأرقام الحساسة داخل البريسنتيشن (شاملة `0.9786`, `0.9152`, `73.54%`, `100.00%`) تخضع لفحص `sync_manifest.py --check`.

---

## 3. تطبيق استقبال الطوارئ (`ER Receiver View` — بدون هاردوير)

- [ ] **بناء صفحة `/er-view` بسيطة وسريعة داخل `web-v1/` (أو كـ Companion PWA):**
  - تفتح بكاميرا الموبايل وتمسح الـ QR اللي بيظهر في **Slide 11** أو الـ **Judge Sandbox**.
  - أو تقبل لصق/تحميل JSON (`ischa.er_handoff.v1`).
  - تعرض للدكتور فورًا:
    - حالة الخطورة (`L0–L3`) مع تحذير التروبونين الإلزامي.
    - الشريان المشتبه به (`LAD / RCA / LCx`) وملاحظة `VF/VT` الصامتة.
    - مؤشر الصدمة (`PAT Risk`) وحالة `2-of-3`.
    - زر تصدير `HL7 FHIR Bundle` (JSON).
    - شارة واضحة: `VIRTUAL_NOT_FOR_INTERVENTION` و`Research Prototype`.
  - **القيمة:** تقفل دائرة العرض أمام الحكام **End-to-End** من الإشارة الخام حتى شاشة دكتور الطوارئ من غير ما تحتاج الهاردوير.

---

## 4. تنظيف الريبو وحزمة المسابقات (Competition & Academic Pack)

- [x] **تحديث [README.md](../README.md):**
  - تعديل `27-slide Keynote` في السطر 51 إلى `14-beat Morph Keynote` وتحديث الرابط إلى `/presentation`.
- [ ] **إضافة ملفات المعايير الاحترافية في جذر الريبو (غير موجودة حالياً):**
  - [ ] **`LICENSE`** (مثلاً MIT أو Apache-2.0 أو All Rights Reserved حسب قرار الفريق).
  - [ ] **`MODEL_CARD.md`** (ملخص رسمي لكل موديل INT8: البيانات، الـ Split، المقاييس، التحيز، والقيود الطبية).
  - [ ] **`SECURITY.md`** (سياسة الخصوصية، التخزين المحلي Offline-first، وعدم إرسال بيانات صحية للسحابة).
- [ ] **تجهيز ملفات العرض المطبوعة/الأكاديمية:**
  - [ ] **Executive One-Pager / Poster A0** (صفحة واحدة قابلة للطباعة بالأرقام الموثقة + QR للموقع والبريسنتيشن).
  - [ ] **Technical Whitepaper (6–8 صفحات إنجليزي):** بصيغة IEEE / Nature style تشمل `Zero-Leakage`, `Ablation (Raw → Fusion → Baseline → Conformal)`, `Real n=355`, `Dry-Electrode SQI`, `FMEA`, والـ `Limitations`.
- [ ] **فيديو Demo عملي (60–90 ثانية):**
  - تسجيل شاشة يوضح بالترتيب:
    1. Slide 01 (`// • ischa` + Aperture Pill) → Slide 02 Morph
    2. Slide 07 (Draggable Before/After Curtain)
    3. Slide 10 (Noise Dial → `0 dB` `100.00% REJECTED`)
    4. Judge Sandbox + مسح QR → `/er-view`
  - جاهز كـ Backup فوري يوم التحكيم.

---

## 5. تجهيز علمي/سريري قبل مرحلة الهاردوير (`Pre-P2`)

- [ ] **مسودة بروتوكول دراسة المتطوعين (`docs/VOLUNTEER_STUDY_PROTOCOL.md`):**
  - عدد المتطوعين (20–30 شخص)، معايير الأمان، خطوات أخذ القراءات على الجاف `316L`، ومقارنة جنب لجنب مع جهاز ECG قياسي (تحليل `Bland-Altman` لـ `HR / ST / SQI`).
- [ ] **ربط المخرجات الحالية بـ [`docs/SAFETY_RISK_FMEA.md`](../docs/SAFETY_RISK_FMEA.md) و[`docs/BLE_GATT_SPEC.md`](../docs/BLE_GATT_SPEC.md):**
  - إضافة فقرة صغيرة في الـ Whitepaper و`MODEL_CARD.md` تربط كل خطر (`Alarm Fatigue`, `Dry-Electrode Noise`, `NSTEMI False Negative`) بالـ mitigation المنفذ فعلياً في الكود.
- [ ] **أولويات AI إضافية (اختياري على Kaggle حسب خطة [`ISCHA_V5_MASTER_IMPROVEMENT_PLAN.md`](ISCHA_V5_MASTER_IMPROVEMENT_PLAN.md)):**
  - خفض `Retake 28.17%` في اختبار المرضى الحقيقيين (`n=355`) باستخدام `MIMIC-IV-ECG` / `EMA baseline`.
  - اختبار الضوضاء الحقيقية من `MIT-BIH STDB` بدل الاقتصار على الضوضاء الاصطناعية.

---

## ترتيب التنفيذ المقترح (من الأسرع والأعلى تأثيراً)

1. **الدفعة 1 (سريع — تنظيف فوري):** تحديث `README.md` + `HeroRunway3D` (`V2→V4`) + `FeatureAtlasSection` + زر `Keynote ↗` في `EditorialNavbar` + `index.html` SEO/OG + أرشفة الـ components غير المستخدمة.
2. **الدفعة 2 (صقل البريسنتيشن):** إكمال العربي `EN/AR` + تجميع `GSAP/QRCode` أوفلاين + تصدير PDF Backup + أسهم تنقل اختيارية.
3. **الدفعة 3 (ميزة تبهر الحكام بدون هاردوير):** بناء صفحة `/er-view` لقراءة الـ QR وعرض تقرير الطوارئ لايف.
4. **الدفعة 4 (ملف المسابقات):** `LICENSE` + `MODEL_CARD.md` + `SECURITY.md` + `One-Pager / Poster` + `Technical Whitepaper` + `VOLUNTEER_STUDY_PROTOCOL.md` + فيديو الـ Demo (60–90 ثانية).
