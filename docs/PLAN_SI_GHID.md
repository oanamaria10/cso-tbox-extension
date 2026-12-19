# Planul și ghidul nostru de proiect

*Proiect DDE, echipă de 2. Documentul ăsta e pentru amândoi: ce facem, cine ce face, cum nu ne încurcăm și cum legăm totul la final.*

---

## Ce facem, pe scurt

Avem o ontologie de informatică, **CSO** (Computer Science Ontology): un arbore cu vreo 15.000 de noțiuni, de genul „inteligență artificială → învățare automată → deep learning”. Arborele rămâne mereu în urmă, pentru că noțiunile noi (de exemplu cele apărute după iulie 2025) apar mai repede decât le adaugă cineva.

Proiectul nostru face asta automat:

1. Citim abstractele articolelor de informatică de pe **arXiv** și găsim expresii frecvente care nu sunt încă în arbore.
2. **AI-ul propune** unde ar trebui pusă fiecare noțiune nouă: sub ce părinte.
3. **Logica verifică** propunerea. Dacă e greșită, o respinge și spune de ce.
4. AI-ul primește motivul și **propune altceva**. Bucla asta e partea „neuro-simbolică” cerută de profesor.

Cum dovedim că merge: ascundem 20% din noțiunile existente și vedem dacă sistemul le pune singur la locul lor. Știm unde stăteau, deci putem număra.

Teoria din spate e exact **Cursul 8** (ancorare semantică și ordine ontologică). Merită citit de amândoi înainte de orice.

---

## Cine ce face

**Membrul A (Oana): datele și partea de AI**
- conturile și resursele Azure, pipeline-urile din Data Factory;
- curățarea articolelor și a ontologiei;
- găsirea noțiunilor noi;
- embeddings și propunerile AI-ului (B0, B1, B2);
- bucla de re-propunere (B4);
- costul și timpul fiecărui pas.

**Membrul B (Daria): logica și evaluarea**
- ontologia scrisă formal (OWL), cu regulile ei;
- lista oficială cu cele 20% noțiuni ascunse;
- verificatorul care acceptă sau respinge propunerile;
- metricile, comparația dintre variante, analiza greșelilor.

**Împreună**
- legarea buclei (săptămâna 6);
- evaluarea manuală a 50 de noțiuni noi, fiecare separat, apoi comparăm cât am fost de acord;
- introducerea și concluziile din paper, prezentarea, demo-ul.

### E o împărțire corectă?

În mare, da. Fiecare are o parte clară, cu un rezultat pe care îl poate arăta, și fiecare acoperă un strat cerut în grilă (A: datele și neuronalul, B: simbolicul și evaluarea).

Două lucruri de spus sincer:

- **A are mai mult de configurat** (Azure, Data Factory, Databricks), iar o parte din cod există deja.
- **B are partea mai grea conceptual.** Verificatorul trebuie să respingă ceva pe bune, nu doar să spună „ok” la tot (detalii în `PENTRU_MEMBRUL_B.md`). Plus toată evaluarea, care e 15% din notă.

Ca să fie echilibrat: B se ocupă de tot capitolul de rezultate din paper, iar A de tot setup-ul de cloud. Dacă unul termină mai repede, preia din partea comună (demo, slide-uri).

---

## Unde ne-am putea călca pe picioare și cum evităm

Ne dăm datele prin **două tabele** cu structura stabilită de la început (folderul `contracts/`):

- `silver.anchoring_candidates`: A scrie propunerile, B le citește;
- `gold.validation_results`: B scrie verdictele, A le citește.

Cât timp respectăm structura asta, putem lucra în paralel. Punctele unde trebuie să ne vorbim:

| Unde | Riscul | Ce facem |
|---|---|---|
| Noțiunile ascunse (holdout) | A are o variantă provizorie, B face varianta oficială | Când B termină `gold.holdout`, A rulează din nou pașii 03–05. Codul lui A trece singur pe varianta oficială |
| Duplicatele | A scoate deja noțiunile existente; B verifică și sinonimele | Nu e o problemă, se completează. B e „ultima plasă de siguranță” |
| „Părintele cel mai specific” | Și promptul AI-ului, și o regulă a lui B se ocupă de asta | Tot complementar: AI-ul încearcă, logica verifică |
| Fișierul de configurare | Amândoi îl modificăm, deci conflicte pe Git | Fiecare modifică doar secțiunea lui; B își adaugă secțiunea lui la final |
| Metricile | Cine calculează ce | A: cost, timp, tokeni. B: calitatea (Hits@k etc.) |

Regula de aur: **schema celor două tabele se schimbă doar împreună**, cu o notă în `DECISIONS.md`.

---

## Calendarul (8 săptămâni)

| Săpt. | Oana (A) | Daria (B) | La final avem |
|---|---|---|---|
| S1 | Citește codul, rulează testele | Citește Cursul 8, explorează CSO | Planul arătat profesorului |
| S2 | Conturi + Azure + Data Factory | CSO → OWL, prima rulare a reasoner-ului | Datele ajung în cloud; ontologia se încarcă |
| S3 | Curățarea datelor în Databricks | Holdout oficial + reguli extrase din date | Tabele curate + `gold.holdout` |
| S4 | Noțiuni candidate + embeddings | Verificatorul, testat pe date de test | Candidați; verificator care merge |
| S5 | Propunerile AI (B0, B1, B2) | Verificatorul rulat pe propunerile reale | Prima comparație B1 vs B2 |
| S6 | Bucla de re-propunere | Motivele de respingere, clare pentru AI | **Împreună:** bucla merge cap-coadă |
| S7 | Rularea completă, costuri | Metrici, greșeli, cazuri de eșec | **Împreună:** evaluarea manuală a 50 de noțiuni |
| S8 | Paper: date, arhitectură, AI | Paper: logică, experiment, rezultate | **Împreună:** introducere, slide-uri, demo |

Grila spune: în fiecare săptămână trebuie să rămână ceva care rulează. Nu lăsăm legarea pe ultima săptămână.

---

## Setup, pas cu pas

### Amândoi

1. **Pe laptop:** Python 3.11, Git, VS Code. În folderul proiectului:
   ```
   python sample_data/make_sample.py
   python tests/run_tests.py
   ```
   Trebuie să apară „OK: 10 teste”.
2. **GitHub:** cont gratuit, plus GitHub Student Developer Pack (education.github.com). Oana creează repo-ul și o invită pe Daria ca colaborator.
3. **Databricks Free Edition** (gratuit, fără card): aici exersăm și testăm înainte de Azure. Legăm repo-ul ca „Git folder”.

### Doar Oana (A)

4. **Kaggle** (gratuit): de acolo luăm datele arXiv. CSO se descarcă fără cont de pe cso.kmi.open.ac.uk.
5. **Azure for Students:** 100 $ credit pe 12 luni, fără card, cu emailul facultății.
6. **În Azure:** resource group, stocare (ADLS), Key Vault, Data Factory. Pașii detaliați sunt în `README.md`.
7. **Databricks în Azure,** abia când suntem gata de rularea reală: așa ne ajung cele 14 zile de probă și creditul.
8. **Modelele AI:** verificăm cota pe contul de student. Embeddings-urile merg gratuit pe cluster; pentru LLM vedem ce cotă avem.
9. **O invităm pe Daria** în resource group cu rolul Contributor (Access control → Add role assignment).

### Doar Daria (B)

4. Local: `pip install owlready2`. Reasoner-ul HermiT vine cu el, dar are nevoie de Java instalat.
5. Acceptă invitația în Azure când vine. Până atunci lucrezi local și în Free Edition, cu datele de test.

**Atenție la credit:** punem o alertă de buget (de exemplu la 50 $), clusterul se oprește singur după 20 de minute, iar după demo ștergem tot resource group-ul.

---

## Cum legăm totul, pas cu pas

Mergem în trepte. Dacă ceva pică, știm exact unde.

1. **Fiecare singur, cu date de test.** A rulează notebook-urile 00–06 în Free Edition. B își rulează notebook-urile pe tabelele produse de A, sau local, pe rândurile generate de `src/tbox_ext/pipeline.py`.
2. **Holdout-ul oficial.** B scrie `gold.holdout`. A rulează din nou 03, 04 și 05, care îl folosesc automat.
3. **Verificatorul real pe propuneri reale.** B rulează validatorul lui pe `silver.anchoring_candidates`. Ne uităm împreună la 20 de verdicte: au sens? Motivul e clar?
4. **Înlocuim verificatorul provizoriu.** În Data Factory schimbăm parametrul `validate_notebook` de la `member_b/11_validate_STUB` la notebook-ul lui B. Nimic altceva nu se schimbă.
5. **Testăm bucla.** Rulăm pipeline-ul experimentului pe un subset mic. Verificăm două lucruri: bucla se oprește singură, iar AI-ul nu mai alege părintele pe care logica l-a respins.
6. **Evaluarea.** B rulează notebook-ul de metrici. Verificăm împreună că cifrele au sens (de exemplu, B4 nu poate avea mai multe propuneri decât candidați).
7. **Rularea finală,** cu un `run_id` nou, pe toți anii aleși. Din acel `run_id` iau toate cifrele din paper.
8. **Salvăm dovezile:** exporturi de tabele, capturi, logurile din MLflow, ca să avem ce arăta dacă la prezentare nu merge cloud-ul.

---

## Paper-ul

| Secțiune | Cine |
|---|---|
| Introducere, motivație | Împreună |
| Date și arhitectură | A |
| Metoda neuronală (candidați, embeddings, LLM) | A |
| Metoda simbolică (OWL, reguli, verificare) | B |
| Experiment și rezultate | B |
| Cost și compromisuri | A |
| Limitări, cazuri de eșec, concluzii | Împreună |
| Cine ce a făcut + declarația de folosire AI | Împreună |

Declarația de folosire AI (din grilă): *„Instrumentele AI au fost utilizate pentru [sarcini]. Codul, afirmațiile și rezultatele generate au fost revizuite de autori. Rezultatele experimentale provin din pipeline-ul predat.”*

Și foarte important: **nicio cifră din paper nu vine din testele locale.** Acelea folosesc un AI fals. Rezultatele vin doar din rularea reală.
