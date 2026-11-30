# دليل الخطوات بالعربي: شو ضايل عليكم

الكود كله جاهز ومجرّب على بيانات تجريبية. ضايلة الأشياء اللي لازم تعملوها إنتو بإيدكم أو بحساباتكم.
الموعد النهائي: **20 ديسمبر 2026**.

مجلد المشروع: `C:\Users\ahmad\Projects\cme434-land-valuation`

لفتح الطرفية وتفعيل البيئة:
```powershell
cd $env:USERPROFILE\Projects\cme434-land-valuation
.venv\Scripts\activate
```

---

## 1. جمع الإعلانات (10 علامات)، وهي أطول خطوة، فابدؤوا فيها فوراً

- اجمعوا **300 إعلان على الأقل** (الأفضل حوالي 330) "Satılık Arsa" في **Kartepe** **يدوياً**. ممنوع البوتات والـ scraping.
- انسخوا `data/templates/listings_template.csv` إلى `data/raw/listings.csv` واملوه. التفاصيل في `docs/DATA_COLLECTION_GUIDE.md`.
- الإحداثيات: افتحوا خريطة الإعلان، ولاقوا نفس النقطة على Google Maps، واعملوا كليك يمين عليها وانسخوا `lat, lon`.
- **لا تسجّلوا** اسم البائع ولا رقم تلفونه.
- قسّموا الشغل: علي ياخد نص الأحياء وأحمد النص الثاني.
- عدّلوا تواريخ الجمع في `config.yaml` (`collection_start` و`collection_end`).
- تأكدوا كمان من إحداثيات مركز بلدية Kartepe في `config.yaml` (تحت `dist_district_centre`).

## 2. Google Earth Engine (جزء من الـ 10 علامات الأولى وجزء من الـ features)

1. ادخلوا على https://code.earthengine.google.com (بدها حساب Google مسجّل في GEE، مجاني للطلاب).
2. الصقوا `gee/01_sentinel2_rgb.js` واضغطوا Run. خذوا screenshot للصورة مع التاريخ للتقرير.
3. الصقوا `gee/02_export_features.js` واضغطوا Run، وبعدين من تبويب **Tasks** شغّلوا الـ 8 exports.
4. نزّلوا ملفات GeoTIFF من Google Drive (مجلد CME434) وحطوها في `data/rasters/`:
   `ndvi.tif, ndbi.tif, mndwi.tif, viirs.tif, elevation.tif, slope.tif, landcover.tif, ghsl_built_change.tif`

## 3. بيانات OpenStreetMap (مرة وحدة)
```powershell
python scripts/01_download_osm.py
```

## 4. تشغيل التحليل كامل
```powershell
python scripts/run_pipeline.py
```
هيك بتطلع الـ dataset والملفات المطلوبة، و Moran's I / LISA، والموديلات الثلاثة مع SHAP، والخريطة.
النتائج بتكون في `data/public/` و `data/outputs/`.

## 5. تجربة التطبيق على جهازكم
```powershell
streamlit run app/streamlit_app.py
```

## 6. GitHub (من حساباتكم)

1. واحد منكم يعمل repository **public** على github.com اسمه مثلاً `cme434-land-valuation`، ويضيف الثاني كـ collaborator.
2. **مهم للعلامة:** لازم يبيّن الـ commit history مساهمة كل عضو. يعني كل واحد يعمل commits من حسابه. مثلاً:
   - علي: `landval/`, `scripts/`, `gee/`, `data/public`
   - أحمد: `app/`, `README.md`, `docs/`, `tests/`, التقرير
   ```powershell
   git config user.name "Ali Suliman"; git config user.email "<إيميل GitHub تبعك>"
   git add landval scripts gee config.yaml requirements.txt .gitignore
   git commit -m "Feature engineering, modelling and pipeline"
   git remote add origin https://github.com/<user>/cme434-land-valuation.git
   git push -u origin main
   ```
3. **انتبهوا:** `data/raw/` و `data/private/` و `demo_data/` لازم ما ينرفعوا أبداً (موجودين في `.gitignore`).

## 7. الاستضافة على Streamlit Community Cloud

1. ادخلوا https://share.streamlit.io بحساب GitHub، واختاروا **New app**.
2. اختاروا الـ repo، والـ branch `main`، و main file: `app/streamlit_app.py`.
3. بعد ما يشتغل، انسخوا الرابط وحطوه في `config.yaml` (`hosted_url`) وفي `README.md`.

## 8. Zenodo DOI

1. ادخلوا https://zenodo.org بحساب GitHub. من **Settings ثم GitHub** فعّلوا الـ repo.
2. على GitHub اعملوا **Release** (مثلاً `v1.0.0`)، وZenodo بيعمل الأرشيف والـ DOI لحاله.
   ملف `.zenodo.json` جاهز، فيه الاسمين كمؤلفين واسم المشرف.
3. حطوا شارة الـ DOI في `README.md` والـ DOI في `config.yaml` (`zenodo_doi`)، وارفعوا التعديل.

## 9. التقرير

القالب في `report/REPORT_TEMPLATE.md`، وفيه كل الأقسام المطلوبة. الأرقام والصور بتطلع أوتوماتيك في `data/outputs/`.
الملحق الخاص (İlan No و URL) موجود في `data/private/report_appendix_listings.csv`. بيروح للتقرير فقط، مش لـ GitHub.

## ✅ قائمة التسليم
- [ ] التقرير: الغلاف فيه العنوان والأسماء والأرقام و"Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"، ورابط GitHub والـ DOI ورابط التطبيق
- [ ] GitHub public وفيه commits من الاثنين
- [ ] Zenodo DOI والشارة في README
- [ ] رابط التطبيق شغّال ومبيّن الأسماء واسم المشرف (موجودين بأعلى كل صفحة)
- [ ] ولا ملف من `demo_data` أو البيانات التجريبية بالتسليم
