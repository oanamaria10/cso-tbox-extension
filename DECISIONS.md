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
