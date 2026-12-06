"""Génère Rapport_Projet_PML_Sujet4_Fraude.pdf depuis rapport.html (Playwright + Chromium).
    python reports/final/make_pdf.py"""
import pathlib
from playwright.sync_api import sync_playwright

here = pathlib.Path(__file__).resolve().parent
with sync_playwright() as p:
    import os
    exe = os.environ.get("CHROMIUM_PATH")  # optionnel : navigateur déjà installé
    b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
    page = b.new_page()
    page.goto((here / "rapport.html").as_uri()); page.wait_for_load_state("networkidle")
    page.pdf(path=str(here / "Rapport_Projet_PML_Sujet4_Fraude.pdf"), format="A4", print_background=True,
             display_header_footer=True, header_template="<span></span>",
             footer_template='<div style="font-size:7pt;color:#888;width:100%;text-align:center;font-family:Inter,sans-serif">'
                             'Page <span class="pageNumber"></span> sur <span class="totalPages"></span></div>',
             margin={"top": "16mm", "bottom": "16mm", "left": "18mm", "right": "18mm"})
    b.close()
print("ok")
