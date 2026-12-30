# SEO, social previews and verified screenshot policy

Public pages have route-specific canonical, title, description, Open Graph/Twitter image and JSON-LD WebPage metadata. The social images below are cropped from actual deployed app screenshots, with source hashes verified against existing 14 October 2026 screenshot manifests. The images are not model-performance evidence.

| Public URL | Social JPEG | Verified source PNG | Source SHA-256 | File size |
| --- | --- | --- | --- | ---: |
| https://smart-factory-app.onrender.com/ | /assets/seo/factory-social.jpg | docs/assets/smart-factory-dashboard.png | dafbc813fb77ed24862494e4c8e3e8fbd1885b674aa0ed83bcab9b7a56bf0c5e | 119695 B |
| https://smart-factory-app.onrender.com/case-study | /assets/seo/maintenance-social.jpg | docs/assets/smart-factory-maintenance.png | 2a7ad9eb98a0eaaf4b69beb9f21685bf120ded06ca319a8631a93241e414ec6e | 105784 B |
| https://smart-factory-app.onrender.com/rul-case-study | /assets/seo/rul-social.jpg | docs/assets/smart-factory-rul.png | c83cc0196befaf2bf1a2f426fd4e70d0d91825911aeebfa863f718bb9e14d084 | 101823 B |

## Interpretation and maintenance

- Fraud Analytics displays historical governed BigQuery reports, not continuously observed transactions.
- Smart Factory and Visual QC operator dashboards are simulations, not actual equipment feeds.
- A model benchmark screenshot must not be interpreted as a deployment or plant-performance result.
- Cropping and JPEG compression are image-delivery changes; no metrics or visual content were invented.
- Robots/sitemap endpoints advertise public page URLs only. Robots policy is not API authorization.
- External search indexing and social card cache refresh times are controlled by third-party crawlers.
- Regenerate preview assets only from provenance-verified screenshots and re-run the local validation script.

## Verification

Run: python scripts/check_seo_assets.py
Then verify public URLs plus /robots.txt and /sitemap.xml after release.
