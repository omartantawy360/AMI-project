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
- [x] **تحديث التوجيه في [vercel.json](../web-v1/vercel.json):**
  - إضافة rewrite لـ `/er-view` → `/er-view.html` مع بقاء `/presentation` → `/presentation.html`.

### ب) توحيد الهوية البصرية والأداء
- [x] **توحيد اللوجو الرسمي (`// • ischa`) والـ Favicon (تم في `76b9a26`):**
  - توحيد `IschaLogo.tsx` و`EditorialNavbar.tsx` و`MonumentalFooter.tsx` و`favicon.svg`/`favicon.png` و`presentation.html` على نفس هندسة `BlueprintIntro.tsx` (`58×19 rx=9.5`, `rotate(-45)`, `#FF3B30`, `Space Grotesk 700`).
  - قرار تصميمي نهائي: الموقع يفضل Dark Precision (لـ 3D Bracelet وX-Ray) والبريسنتيشن تفضل Light Editorial (للبروجكتور).
- [x] **مراجعة وزن الفيديو [ischa-intro.mp4](../archive/legacy_v1_v3/ischa-intro.mp4) (`5.15 MB`):**
  - تم التحقق أنه غير مستورد في `web-v1/src/` وتمت أرشفته داخل `archive/legacy_v1_v3/ischa-intro.mp4` لتخفيف الـ deploy.
- [x] **تنظيف الملفات المهملة (Dead Legacy Components):**
  - تم نقل 9 components غير مستوردة إلى `archive/legacy_v1_v3/web_components/` (`AccessEconomics`, `BenchmarkMonograph`, `DesignSystemSection`, `DossierModal`, `GoldenHourScrub`, `HardwareBlueprint`, `SafetyFooter`, `TacticalHud`, `TechnologyMonograph`).
  - تم الإبقاء على `HeroCinema.tsx` لأن `scripts/sync_manifest.py` يقرأه في الـ CI لفحص الأرقام.
  - تم خفض حجم CSS المجمع من `98.62 kB` إلى **`88.94 kB`** مع نجاح `npm run build` و`pytest`.
- [ ] **فحص Responsive & Mobile (`390×844` + `768×1024`):**
  - اختبار التمرير (`HeroRunway3D`، `JudgeSandboxSection`، `GradCamViewer`، و`FeatureAtlasSection`) على شاشات الموبايل والتابلت.

---

## 2. تحسينات البريسنتيشن (`web-v1/public/presentation.html`)

- [x] **تحسين الترجمة العربية (`EN / AR`) جزئياً:**
  - إضافة `data-i18n` وترجمات عربية لـ `s04` و`08A`/`09A` CTAs و`s12_disc` وعنواني `Q&A Drawer` و`5 Limitations`. (يمكن لاحقاً ترجمة نصوص الكروت الداخلية وجدول الـ Q&A بالكامل لو احتجنا عرضاً عربياً 100%).
- [x] **تشغيل الأنميشن والـ QR بدون إنترنت (100% Offline):**
  - تحميل وحفظ `gsap.min.js` محلياً في `web-v1/public/presentation-assets/gsap.min.js` وربطه مباشرة بدل الـ CDN.
  - إزالة رابط الـ `qrcode` CDN الذي كان يرجع `404` والاعتماد على الـ inline SVG QR المدمج مباشرة في **Slide 11**.
- [x] **نسخة PDF Backup (14 صفحة widescreen):** [`reports/ISCHA_V4_KEYNOTE_BACKUP_14P.pdf`](ISCHA_V4_KEYNOTE_BACKUP_14P.pdf) (`2.09 MB` · 14 صفحة بدقة `1920×1080` احتياطي ليوم التحكيم).
- [x] **أسهم تنقل اختيارية للماوس/التاتش وأزرار `08A`/`09A`:**
  - إضافة أسهم هادية (`‹ ›`) أسفل اليمين وتحويل `Press →` في `08A` و`09A` إلى أزرار قابلة للضغط مباشرة.
- [x] **تحديث الـ Presenter HUD (`Press P`) و`nav-preview`:**
  - تحديث عنوان `01` إلى `ischa v4 Masthead Cover` وإضافة توقيت مقترح لكل Beat داخل عرض الـ 3 دقائق (`180s`).
- [ ] **اختبار مسح QR داخل Slide 11 بكاميرا موبايل حقيقية** والتأكد من قراءته من شاشة بروجكتور/لابتوب.

---

## 3. تطبيق استقبال الطوارئ (`ER Receiver View` — بدون هاردوير)

- [x] **بناء صفحة [`/er-view`](../web-v1/public/er-view.html) داخل `web-v1/`:**
  - تقرأ QR بكاميرا الموبايل (عبر `BarcodeDetector`) أو تقبل لصق/رفع `.json` (`ischa.er_handoff.v1`) أو `?data=` مع 3 أزرار Demo جاهزة (`STEMI`, `Retake Amber`, `L0 Clear`).
  - تعرض للدكتور فورًا: حالة الخطورة (`L0–L3`) مع تحذير التروبونين الإلزامي، الشريان المشتبه (`LAD/RCA/LCx`)، `OMI Equivalent`، `PAT Shock Risk`، وملاحظة `VF/VT` الصامتة.
  - زر تصدير **`HL7 FHIR Bundle` (`.json`)** + زر طباعة + دعم **`EN / AR`** + شارة `VIRTUAL_NOT_FOR_INTERVENTION`.

---

## 4. تنظيف الريبو وحزمة المسابقات (Competition & Academic Pack)

- [x] **تحديث [README.md](../README.md):**
  - تعديل `27-slide Keynote` في السطر 51 إلى `14-beat Morph Keynote` وتحديث الرابط إلى `/presentation`.
- [x] **إضافة ملفات المعايير الاحترافية في جذر الريبو:**
  - [x] **`LICENSE`** ([`LICENSE`](../LICENSE)) — MIT مع إشعار بحثي طبي صريح.
  - [x] **`MODEL_CARD.md`** ([`MODEL_CARD.md`](../MODEL_CARD.md)) — ملخص رسمي لكل موديل INT8، Zero-Leakage، التجربة المرفوضة `HARD-NEG`، والقيود الطبية.
  - [x] **`SECURITY.md`** ([`SECURITY.md`](../SECURITY.md)) — سياسة الخصوصية، Offline-first، وتشفير `BLE/NVS` المخطط لـ `P2`.
- [ ] **تجهيز ملفات العرض المطبوعة/الأكاديمية:**
  - [x] **Executive One-Pager (A4 PDF + HTML):** [`reports/ISCHA_V4_ONE_PAGER.pdf`](ISCHA_V4_ONE_PAGER.pdf) و[`reports/ISCHA_V4_ONE_PAGER.html`](ISCHA_V4_ONE_PAGER.html) (صفحة واحدة قابلة للطباعة باللوجو الموحد والأرقام الموثقة + 3 QR codes حقيقية لـ Web / Keynote / `/er-view`).
  - [x] **Technical Whitepaper (6 صفحات إنجليزي PDF + HTML):** [`reports/ISCHA_V4_TECHNICAL_WHITEPAPER.pdf`](ISCHA_V4_TECHNICAL_WHITEPAPER.pdf) و[`reports/ISCHA_V4_TECHNICAL_WHITEPAPER.html`](ISCHA_V4_TECHNICAL_WHITEPAPER.html) (`Zero-Leakage`, `Ablation`, `Real n=355`, `Dry-Electrode SQI`, `C99`, `Limitations`, `P2→P3 Roadmap`).
- [ ] **فيديو Demo عملي (60–90 ثانية):**
  - تسجيل شاشة يوضح بالترتيب:
    1. Slide 01 (`// • ischa` + Aperture Pill) → Slide 02 Morph
    2. Slide 07 (Draggable Before/After Curtain)
    3. Slide 10 (Noise Dial → `0 dB` `100.00% REJECTED`)
    4. Judge Sandbox + مسح QR → `/er-view`
  - جاهز كـ Backup فوري يوم التحكيم.

---

## 5. تجهيز علمي/سريري قبل مرحلة الهاردوير (`Pre-P2`)

- [x] **مسودة بروتوكول دراسة المتطوعين ([`docs/VOLUNTEER_STUDY_PROTOCOL.md`](../docs/VOLUNTEER_STUDY_PROTOCOL.md)):**
  - عدد المتطوعين (20–30 شخص)، معايير الأمان، خطوات أخذ القراءات على الجاف `316L`، ومقارنة جنب لجنب مع جهاز ECG قياسي (تحليل `Bland-Altman` لـ `HR / ST / SQI`) مع تذكير بموافقة الـ IRB.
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
