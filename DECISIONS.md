# Jurnal de decizii

Orice schimbare a interfetei A ↔ B se noteaza aici, cu data si acordul ambilor.

| # | Decizie | De ce | Cine |
|---|---|---|---|
| D1 | Domeniu: CSO + metadate arXiv (categorii cs.*) | date publice cu licenta clara, volum real pentru Spark, domeniu pe care il putem judeca | A+B |
| D2 | Interfata: `silver.anchoring_candidates` (A→B) si `gold.validation_results` (B→A), schemele din `contracts/` | lucru in paralel fara blocaje | A+B |
| D3 | B4 la iteratia 0 = copie a lui B2; B3 nu se scrie separat, B il obtine validand B2 | o singura sursa pentru propunerile LLM, comparatie corecta B2/B3/B4 | A+B |
| D4 | Pana la livrarea `gold.holdout`, A foloseste `silver.holdout_stub` (20% frunze, seed 42, stratificat pe adancime) | A poate dezvolta fara sa astepte | A |
| D5 | LLM-ul ruleaza pe tot `holdout_oracle` si pe un esantion de 300 din `novel` | cost controlat; `novel` se evalueaza oricum manual | A |
| D6 | Etichetele din holdout se folosesc doar la alegerea setului de evaluare, niciodata ca intrare pentru predictie | evitarea scurgerilor de informatie | A+B |
| D7 | Embeddings cache dupa sha256(text)+model+dim | rerulari fara cost suplimentar | A |
| D8 | Prag de similaritate tau inainte de LLM (functia alpha_{k,tau} din Cursul 8); sub prag → "la expert" | aliniere cu cursul; tau devine variabila experimentala (acoperire vs precizie) | A |
| D9 | `context_sources` (ID-ul arXiv al fiecarui context) adaugat in `anchoring_candidates` | provenienta (Cursul 3): o propunere fara sursa e doar o ipoteza | A+B |
| D10 | Contract de date + carantina in 01 (`silver.papers_quarantine`) | Cursul 2: randurile invalide nu dispar tacit | A |
| D11 | Furnizor configurabil: embeddings open-source pe cluster sau Azure OpenAI; LLM Azure OpenAI sau API compatibil OpenAI | cota Azure OpenAI pe Azure for Students poate fi foarte mica | A |
| D12 | Sinonimele CSO (`relatedEquivalent`, `preferentialEquivalent`) devin `skos:altLabel` pe clasa preferata, NU clase OWL echivalente | `relatedEquivalent` e zgomotos: clasele echivalente ar uni ramuri si ar strica subsumarea si disjunctiile. Duplicatele se prind oricum prin indexul de etichete | B |
| D13 | Holdout oficial: 20% din frunzele de adancime >= 2, stratificat pe adancime (metoda celui mai mare rest), seed 42, scos impreuna cu sinonimele; `verify_holdout` refuza scrierea daca e scurgere | reproductibil, fara scurgeri (D6), fiecare nod ascuns are cel putin un parinte ramas | B |
| D14 | Validatorul simbolic are reguli R0 (parinte necunoscut), R1 (duplicat: eticheta/sinonim/ortografie/acronim), R2 (prea general), R4 (ramuri disjuncte + dovada din categoriile arXiv), R3 (nu e cel mai specific). R0 si R4 sunt contradictii logice ("HARD"), R2/R3 reguli de calitate | un reasoner singur accepta aproape tot (Cursul 8, extensie conservativa); R4 e interactiunea neuro-simbolica: date reale corecteaza AI-ul | B |
| D15 | Disjunctiile se extrag doar din TBox-80; legatura categorie arXiv -> ramura CSO e o harta explicita in `config.member_b.validator.category_map` (cs.AI, cs.LG ignorate: prea generale) | fara scurgeri din holdout; ipoteza vizibila si modificabila, de verificat pe CSO real prin `audit_on_gold` | B |
| D16 | Evaluarea se face pe intersectia candidatilor comuni tuturor metodelor; un refuz (B3/B4/"none") conteaza ca ratare la Hits@1 si e raportat separat ca acoperire/precizie/rata de expert | LLM-ul poate rula doar pe un esantion; comparatii corecte | B |
