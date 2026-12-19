# Pentru Daria (Membrul B): ce e gata și ce ai de făcut

Salut, Daria! Aici e tot ce îți trebuie ca să-ți începi partea fără să te uiți prin tot repo-ul. Citește întâi `docs/PLAN_SI_GHID.md` (planul comun), apoi documentul ăsta.

---

## Ce a făcut deja Oana (Membrul A)

Partea de date și de AI e scrisă și testată local. N-a rulat încă în Azure.

- **Data Factory:** pipeline-uri care aduc articolele arXiv și ontologia CSO în cloud și pornesc notebook-urile în ordine.
- **Notebook-urile 01–02:** curăță articolele (cu carantină pentru cele stricate) și transformă CSO în două tabele: `silver.cso_topics` (noțiunile) și `silver.cso_edges` (legăturile).
- **Notebook-ul 03:** găsește noțiunile noi din abstracte, cu frazele în care apar și articolul de unde vine fiecare frază.
- **Notebook-ul 04:** embeddings pentru noțiunile din arbore și pentru candidați.
- **Notebook-ul 05:** propunerile pentru părinte. Sunt mai multe variante, pe care le compari tu la evaluare:
  - **B0:** potrivire de cuvinte;
  - **B1:** doar embeddings;
  - **B2:** embeddings + LLM care alege;
  - **B4:** începutul buclei, identic cu B2 la iterația 0.
- **Notebook-ul 06:** pentru propunerile respinse de tine, îi dă LLM-ului motivul și cere altă propunere. Data Factory repetă de cel mult 2 ori.

Ca să poată lucra până ești gata, Oana a pus două **piese provizorii** în locul tău:

- `silver.holdout_stub`: o listă provizorie cu noțiunile ascunse;
- `notebooks/member_b/11_validate_STUB.py`: un verificator „de jucărie”, cu două reguli simple (duplicat, părinte prea general).

Tu le înlocuiești pe amândouă cu variantele reale, păstrând **aceeași structură a tabelelor**. Așa nu trebuie schimbat nimic în codul ei.

---

## Ce ai tu de făcut

### 1. Ontologia în OWL + noțiunile ascunse (S2–S3)

**Pornești de la:** `silver.cso_topics` și `silver.cso_edges`.

**Ce faci:**
- transformi CSO în OWL: fiecare noțiune devine o clasă, iar „A superTopicOf B” devine „B subClassOf A”;
- hotărăști ce faci cu sinonimele (`relatedEquivalent`): clase echivalente sau doar etichete alternative. Scrii decizia în `DECISIONS.md`;
- ascunzi 20% din noțiuni. Sugestie: frunze (noțiuni fără copii), alese la întâmplare dar reproductibil (cu seed), și împărțite egal pe adâncimi. Scrii rezultatul în **`gold.holdout`**, cu coloanele `topic_id`, `label`, `depth`, `gold_parents`, `holdout_version`;
- scoți odată cu o noțiune și sinonimele ei. Altfel sistemul o „vede” sub alt nume.

**E gata când:** reasoner-ul încarcă ontologia (TBox-ul fără cele 20%) și spune că e consistentă. `gold.holdout` există și fiecare noțiune ascunsă are cel puțin un părinte rămas în arbore.

### 2. Verificatorul real (S4–S6): cea mai importantă parte

**Pornești de la:** `silver.anchoring_candidates`, rândurile cu `rank = 1`. Pentru B3 validezi metoda `B2`; pentru buclă validezi `B4` la fiecare iterație.

**Ce scrii:** în **`gold.validation_results`**, pentru fiecare propunere, unul din trei verdicte: `accepted`, `rejected` sau `duplicate_of`. La o respingere completezi și:

- `explanation`: motivul, scurt și în engleză, pentru că îl citește LLM-ul;
- `forbidden_parents`: părinții care nu mai au voie să fie aleși.

**Un lucru important, din Cursul 8:** dacă adaugi o noțiune nouă sub un singur părinte, ontologia rămâne aproape mereu coerentă („t ⊑ C* cu t nou e conservativ automat”). Deci un reasoner singur, fără alte informații, va spune „ok” aproape la tot, iar bucla nu va avea ce corecta. Ca verificarea să conteze, ai nevoie de **reguli care chiar pot fi încălcate**. Câteva idei, de la ușor la greu:

1. **Duplicat:** eticheta candidatului (normalizată) sau un sinonim există deja → `duplicate_of`.
2. **Prea general:** părintele propus e rădăcina sau un nod de pe primul nivel → `rejected`.
3. **Nu e cel mai specific:** printre opțiunile propuse (rândurile B1 ale aceluiași candidat) există un descendent al părintelui ales care se potrivește la fel de bine → `rejected`, cu descendentul sugerat.
4. **Ramuri incompatibile (ideea cea mai bună pentru paper):**
   - Din CSO, găsești perechi de ramuri mari care nu au **niciun** descendent comun și le declari disjuncte (OWL `DisjointClasses`).
   - Apoi folosești **articolele din care vine candidatul**: coloana `context_sources` îți dă ID-urile arXiv, iar în `silver.papers` vezi categoriile lor (cs.CV, cs.DB…).
   - Legi categoriile arXiv de ramurile CSO. Dacă candidatul apare aproape numai în articole de computer vision, dar e propus sub o noțiune din ramura „baze de date”, iar cele două ramuri sunt disjuncte, reasoner-ul găsește contradicția → `rejected`, cu motiv de tipul „parent X is in branch Databases, but the candidate appears mostly in Computer Vision papers; these branches are disjoint”.
   - Asta e exact interacțiunea neuro-simbolică pe care o vrea profesorul: logica folosește date reale ca să corecteze AI-ul.

Câte reguli faci și cum le combini e decizia ta. Ce contează e să poți explica de ce respinge fiecare regulă.

**Unelte:** `owlready2` (are HermiT inclus; cere Java) sau `z3-solver` pentru verificări de tip „se contrazic regulile?”. Ambele sunt explicate în cursurile 4, 5 și 8.

**Important: în Databricks lucrăm pe Serverless, nu pe cluster.** Contul Azure for Students nu are voie la mașini proprii în Germany West Central, singura zonă permisă unde există Databricks. În notebook alegi sus **Serverless** în loc de un cluster.

- Prima celulă din notebook-ul tău: `%pip install z3-solver owlready2`.
- **Z3** merge pe Serverless. Testează-l întâi într-un notebook mic.
- **HermiT** (din owlready2) pornește Java, iar pe Serverless s-ar putea să nu fie permis. Testează devreme. Dacă nu merge, faci verificările cu **Z3 + reguli în Python**, ceea ce ajunge pentru proiect. Scrie alegerea în `DECISIONS.md`.
- Pe Serverless nu merg `sparkContext`, `.cache()` și căile locale de tip `/local_disk0`. Pentru fișiere temporare folosește un Volume: `/Volumes/tbox_ext/bronze/raw/...`.

**E gata când:**
- notebook-ul primește `run_id` și `iteration`;
- scrie în `gold.validation_results`;
- la final face `dbutils.notebook.exit(json.dumps({"n_validated": ..., "n_rejected_b4": ...}))`, ca să știe Data Factory când oprește bucla;
- o parte din propuneri sunt chiar respinse, cu motive care au sens.

### 3. Evaluarea (S7)

**Pornești de la:** `silver.anchoring_candidates`, `gold.validation_results`, `gold.holdout`.

**Metrici de calitate,** pe setul `holdout_oracle`, pentru fiecare variantă B0–B4:

- **Hits@1 / Hits@5:** părintele corect e pe primul loc / în primele 5. Dacă noțiunea avea mai mulți părinți, oricare dintre ei se numără ca nimerit.
- **MRR:** media lui 1/(locul pe care e părintele corect).
- **Wu-Palmer:** punctaj parțial dacă ai ales o noțiune „aproape” de cea corectă. Se calculează cu 2 × adâncime(strămoș comun) / (adâncime(a) + adâncime(b)).
- **Pentru B3 și B4,** care pot și refuza: *acoperirea* (câte au primit un părinte acceptat) și *precizia* (câte dintre cele acceptate sunt corecte).
- **Rata de consistență:** câte adăugări lasă ontologia fără contradicții.
- **Rata de duplicate:** câte noțiuni „noi” existau deja sub alt nume.
- **Costul uman (Cursul 8):** câte au ajuns „la expert” (sub pragul τ sau fără părinte).

**Comparații:** B1 vs B2 (ajută LLM-ul?), B2 vs B3 (ajută verificarea?), B3 vs B4 (ajută bucla?). Opțional, un test statistic simplu (McNemar) ca să vezi dacă diferențele nu sunt întâmplătoare.

**Analiza greșelilor:**
- 3–5 exemple concrete de greșeli, explicate;
- cel puțin un caz în care bucla a corectat AI-ul;
- cel puțin un caz în care a eșuat. Grila cere explicit cazuri de eșec.

### 4. Evaluarea manuală (S7, împreună cu Oana)

- Luați 50 de noțiuni din setul `novel` (cele cu adevărat noi).
- Fiecare spune separat, fără să vă uitați unul la altul: e o noțiune reală de informatică? Părintele propus e corect?
- Calculați acordul dintre voi (Cohen's kappa) și scrieți pe scurt regulile după care ați judecat.

### 5. Paper-ul

Tu scrii **metoda simbolică** și **experimentul + rezultatele**. Restul e împărțit ca în `PLAN_SI_GHID.md`.

---

## Cum lucrezi fără să aștepți după Oana

- **Local:** rulezi `python sample_data/make_sample.py` și `python tests/run_tests.py`. Apoi, din `src/tbox_ext/pipeline.py`, poți genera rânduri de propuneri pe date de test și îți testezi verificatorul pe ele (vezi cum le folosește testul `test_end_to_end_local`).
- **Azure Databricks (Serverless):** după ce Oana rulează notebook-urile `01` și `02`, ai tabele reale în `tbox_ext`. Oana te adaugă în workspace și îți dă drepturi pe catalog.
- **Schema tabelelor:** e în `contracts/` (SQL + JSON Schema) și în `src/tbox_ext/interface.py`. Funcția `validation_row(...)` îți verifică rândurile înainte să le scrii.

## Reguli între noi

- Structura celor două tabele o schimbăm doar împreună, cu o notă în `DECISIONS.md`.
- Lucrezi pe o ramură Git separată; Oana îți aprobă PR-urile, iar tu pe ale ei.
- Fiecare trebuie să poată explica tot proiectul, pentru că examenul de 60% e individual.
- Nicio cifră din paper din teste sau din date de test. Doar din rularea reală.

---

## Dacă folosești un asistent AI

Grila permite AI ca asistent, cu condiția să verifici tot ce produce și să poți explica. Dacă vrei să lucrezi cu un asistent (Claude, ChatGPT etc.), dă-i repo-ul și textul de mai jos:

> Lucrez la un proiect de master DDE (Distributed Data Engineering), în echipă de 2. Proiectul extinde automat ontologia CSO (Computer Science Ontology) cu concepte noi din abstracte arXiv, pe Azure Data Factory + Azure Databricks. Colega mea (Membrul A) a făcut partea de date și AI: ingestie, candidați, embeddings, propuneri de părinte cu LLM (metodele B0, B1, B2, B4) și bucla de re-ancorare. Eu sunt Daria, Membrul B, și fac partea simbolică și evaluarea: (1) CSO → OWL și holdout-ul oficial `gold.holdout`; (2) validatorul real care scrie `gold.validation_results` (accepted / rejected / duplicate_of, cu explanation și forbidden_parents); (3) evaluarea (Hits@k, MRR, Wu-Palmer, acoperire, precizie, consistență, duplicate, cost uman, analiza erorilor). Teoria e din Cursul 8 (ancorare semantică α_k,τ, subsumare, coerență, extensie conservativă, retragerea ancorei din nucleul unsat).
>
> Înainte să propui cod, citește: `docs/PLAN_SI_GHID.md`, `docs/PENTRU_MEMBRUL_B.md`, `README.md`, `contracts/`, `src/tbox_ext/interface.py`, `src/tbox_ext/cso.py`, `src/tbox_ext/validator_stub.py`, `notebooks/member_b/` și `notebooks/member_a/_common.py`.
>
> Reguli:
> - nu schimba structura tabelelor-interfață;
> - notebook-urile mele folosesc `%run ../member_a/_common` și aceiași parametri (`run_id`, `iteration`);
> - nu inventa rezultate sau surse;
> - explică-mi fiecare alegere, pentru că trebuie s-o pot susține singur la examen.
>
> Vreau să începem cu [pasul la care ești].

---

## Unde găsești restul

- `README.md`: structura repo-ului și setup-ul Azure, detaliat
- `notebooks/member_b/README_MEMBER_B.md`: rezumatul tehnic al părții tale
- `DECISIONS.md`: deciziile luate până acum
- Cursurile 3, 4, 5 și 8 (PDF-urile de la DDE), mai ales **Cursul 8**
