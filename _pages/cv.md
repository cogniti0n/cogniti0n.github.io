---
layout: default
permalink: /cv/
title: CV
nav: true
nav_order: 3
cv_format: rendercv # content lives in _data/cv.yml
# cv_pdf: /assets/pdf/cv.pdf # uncomment to show a PDF download button
redirect_from:
  - /resume
---

<!-- Same as the theme's `cv` layout, plus the style fix below -->
<link rel="stylesheet" href="{{ '/assets/css/al-folio-cv.css' | relative_url }}">
<style>
  /* that layout leaves stray list bullets next to the date badges */
  .cv .list-group-item {
    list-style: none;
  }
</style>

{% al_folio_cv_render %}
