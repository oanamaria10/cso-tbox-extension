# Proiectul nostru, explicat de la zero

*Pentru cineva care n-a mai auzit niciodată de ontologii, cloud sau AI. Fără grabă, pas cu pas.*

---

## 1. Povestea pe scurt

Imaginează-ți o **bibliotecă uriașă** în care fiecare carte stă pe un raft anume. Rafturile sunt organizate frumos: „Știință → Informatică → Inteligență artificială → Învățare automată”.

În fiecare zi apar cărți noi despre lucruri care nu existau ieri. Bibliotecarul nu le mai face față, așa că multe cărți noi stau pe jos, nepuse nicăieri.

**Proiectul nostru construiește un ajutor de bibliotecar:**
- găsește singur subiectele noi;
- propune pe ce raft să le pună;
- verifică dacă raftul are sens;
- dacă a greșit, se corectează.

Asta e tot proiectul. Restul sunt detaliile despre *cum* facem asta.

---

## 2. Ce e CSO și de ce avem nevoie de el

### Ce e CSO

**CSO** vine de la *Computer Science Ontology*, adică „Ontologia Informaticii”. E chiar „sistemul de rafturi” din povestea noastră, doar că nu pentru cărți, ci pentru **noțiuni de informatică**. Are cam 15.000 de noțiuni, așezate ca un arbore genealogic:

```
informatică
 └── inteligență artificială
      └── învățare automată
           ├── deep learning
           │    ├── rețele neuronale convoluționale
           │    └── rețele neuronale pe grafuri
           └── învățare prin recompensă
```

Fiecare noțiune are un „părinte”, o noțiune mai generală. „Deep learning” e un fel de „învățare automată”, deci „învățare automată” e părintele lui.

Pe lângă asta, CSO mai știe și **sinonime**, adică nume diferite pentru același lucru („recommender systems” și „recommendation systems”).

### De ce ne trebuie CSO

Tema proiectului e literal *„extinderea automată a unei ontologii cu concepte noi”*. Ca să extinzi ceva, trebuie să ai ce extinde. CSO e acel ceva. Iar dintre ontologiile pe care le-am fi putut alege, CSO se potrivește cel mai bine:

1. **E despre informatică, adică despre ce știm noi.** Când sistemul propune „rețele neuronale pe grafuri → sub deep learning”, ne dăm seama singuri dacă e corect. Pe o ontologie de medicină sau de drept am avea nevoie de un doctor sau de un avocat ca să ne verifice.
2. **Rămâne în urmă, deci problema e reală.** CSO a fost construită în mare parte automat, din articole științifice, și se actualizează rar. Ultima versiune (3.5) e din iulie 2025, deci tot ce a apărut după lipsește. Proiectul nostru rezolvă exact problema asta.
3. **E mare, dar nu uriașă.** 15.000 de noțiuni e destul ca problema să fie serioasă, dar puțin cât să poată fi verificată de un calculator.
4. **Are exact ce ne trebuie:** părinți (ca să știm unde se pune o noțiune) și sinonime (ca să nu adăugăm de două ori același lucru).
5. **E gratuită și publică** (licență CC BY 4.0: o putem folosi dacă spunem de unde e).
6. **E cunoscută în cercetare,** deci în paper putem cita alte lucrări care au folosit-o.

**O frază de ținut minte:** CSO e „harta” pe care vrem s-o completăm, iar articolele de pe arXiv sunt locurile unde descoperim teritoriile noi.

---

## 3. Ce e arXiv și de ce îl folosim

**arXiv** e un site unde cercetătorii își pun articolele, de obicei înainte să le publice oficial. Pentru informatică e locul unde apar **primele** noțiunile noi.

Îl folosim pentru că:
- e la zi: aici vedem noțiunile noi înaintea oricui;
- e gratuit (licență CC0, adică fără restricții);
- e mare (milioane de articole), deci are sens să folosim mai multe calculatoare deodată;
- e tot despre informatică, la fel ca CSO.

Nu citim articolele întregi, ci doar **rezumatele** lor (abstractele): câteva fraze care spun despre ce e articolul.

---

## 4. Ce face sistemul, ca o rețetă

**Pasul 1: aducem ingredientele.** Luăm rezumatele de pe arXiv și ontologia CSO și le punem „în cloud”, adică pe calculatoare închiriate de la Microsoft.

**Pasul 2: le spălăm.** Scoatem ce e stricat (rezumate goale, duplicate), păstrăm doar articolele de informatică. Ce aruncăm nu dispare: punem deoparte, cu motivul, ca să putem verifica.

**Pasul 3: găsim noțiunile noi.** Căutăm expresii care apar des în rezumate („graph neural network”, „prompt engineering”) și care nu sunt încă în CSO. Pentru fiecare păstrăm câteva fraze în care apare și din ce articol vine.

**Pasul 4: AI-ul propune un raft.** Calculatorul transformă fiecare noțiune în numere (embeddings), în așa fel încât noțiunile cu sens apropiat să aibă numere apropiate. Așa găsește cele mai apropiate 10 noțiuni din CSO: candidații pentru părinte. Apoi un model de limbaj (un AI ca ChatGPT) îl alege pe cel mai potrivit și explică de ce.

**Pasul 5: logica verifică.** Un verificator cu reguli clare se uită la propunere. Exemple de reguli:
- „există deja sub alt nume?” → atunci nu e nouă;
- „părintele e prea general, de exemplu doar «informatică»?” → respins;
- „noțiunea apare doar în articole de computer vision, dar a fost pusă la «baze de date»?” → respins.

**Pasul 6: dacă a greșit, AI-ul încearcă din nou.** Verificatorul îi spune AI-ului *de ce* a respins. AI-ul alege alt părinte, fără să-l mai poată alege pe cel respins. Facem asta de cel mult 2 ori.

**Pasul 7: dăm notă sistemului.** Vedem cât de des a ghicit corect.

---

## 5. De ce și AI, și logică? Nu ajunge una?

Gândește-te la un **elev isteț** și la un **profesor cu baremul în mână**.

- **AI-ul e elevul isteț:** înțelege limbajul, se descurcă cu cuvinte pe care nu le-a mai văzut, are intuiție. Dar uneori răspunde sigur pe el și greșit.
- **Logica e profesorul cu baremul:** nu are intuiție și nu poate citi text, dar nu se păcălește. Dacă o regulă e încălcată, o vede sigur.

Singur, elevul greșește uneori. Singur, profesorul nu poate rezolva nimic. **Împreună:** elevul propune, profesorul corectează, elevul învață din corectură și propune din nou.

Asta înseamnă **„neuro-simbolic”**: „neuro” e partea de AI, „simbolic” e partea de logică. Profesorul de la curs vrea să vedem că cele două **chiar vorbesc între ele**, nu doar că există amândouă.

---

## 6. Cum știm că merge? Facem un test cu răspunsuri ascunse

Problema: dacă sistemul pune o noțiune nouă undeva, de unde știm că e corect?

Trucul: **ascundem 20% din noțiunile care există deja în CSO**, ca și cum n-ar fi existat niciodată. Apoi îi dăm sistemului rezumatele și vedem dacă le „redescoperă” și le pune înapoi exact unde erau.

E ca la un test: profesorul acoperă răspunsurile, elevul răspunde, apoi descoperă răspunsurile și verifică.

Ca să vedem ce aduce fiecare piesă, comparăm 5 variante ale sistemului:

| Varianta | Ce face | Pe înțeles |
|---|---|---|
| B0 | potrivire de cuvinte | „ghicesc după cuvintele comune” |
| B1 | doar embeddings | „aleg ce pare cel mai apropiat ca sens” |
| B2 | embeddings + AI care alege | „mă gândesc și aleg dintre 10 variante” |
| B3 | B2 + verificatorul | „profesorul taie răspunsurile greșite” |
| B4 | B3 + încercăm din nou | „după ce sunt corectat, mai încerc o dată” |

Dacă B4 iese mai bine decât B2, am arătat că „elevul + profesorul” e mai bun decât elevul singur. Asta e concluzia pe care sperăm s-o dovedim. Dar oricare ar fi rezultatul, îl raportăm cinstit.

Mai luăm și 50 de noțiuni cu adevărat noi și le judecăm noi doi, fiecare separat, apoi vedem cât de des am fost de acord.

---

## 7. Tehnologiile, ca o fabrică

| Tehnologie | Ce e, pe înțeles | Rolul ei la noi |
|---|---|---|
| **Azure** | calculatoare închiriate de la Microsoft | aici rulează totul |
| **Data Factory** | banda transportoare și șeful de tură | aduce datele și pornește pașii în ordine |
| **ADLS** | un hard disk uriaș în cloud | aici stau fișierele |
| **Databricks** | atelierul cu mai mulți muncitori | aici rulează codul, pe mai multe calculatoare deodată |
| **Spark** | felul în care atelierul împarte munca | taie treaba mare în bucăți și le face în paralel |
| **Delta** | rafturi cu registru | tabelele noastre, care țin minte și istoricul |
| **Bronze / Silver / Gold** | trei rafturi: brut, curățat, gata | cum ne organizăm datele |
| **Embeddings** | transformarea cuvintelor în numere | ca AI-ul să „simtă” sensul |
| **LLM** | un AI care înțelege limbajul | alege părintele potrivit |
| **OWL** | limbajul în care se scriu ontologiile | CSO scrisă formal, cu reguli |
| **Reasoner** | programul care verifică regulile | verificatorul nostru |
| **GitHub** | locul unde ținem codul, împreună | ca să lucrăm amândoi pe același proiect |

---

## 8. Cine ce face

- **Oana (Membrul A): elevul isteț și fabrica.** Aduce și curăță datele, găsește noțiunile noi, face partea de AI și bucla de reîncercare.
- **Daria (Membrul B): profesorul cu baremul și notele.** Scrie ontologia cu reguli, ascunde cele 20%, face verificatorul și calculează cât de bine merge sistemul.
- **Împreună:** legăm cele două părți, judecăm cele 50 de noțiuni noi, scriem paper-ul și facem prezentarea.

Ne dăm datele prin **două tabele**, ca două cutii poștale. Oana pune propunerile în una, Daria pune verdictele în cealaltă. Cât timp nu schimbăm forma cutiilor, putem lucra fiecare în ritmul lui.

---

## 9. Ce predăm la final

- codul (pe GitHub);
- un **draft paper**, adică o lucrare scurtă scrisă ca un articol științific: problema, metoda, experimentul, rezultatele, limitele;
- o **prezentare cu demo**, unde arătăm sistemul mergând pe un exemplu, inclusiv un caz în care a greșit;
- declarația că am folosit AI ca ajutor și am verificat tot ce a produs.

---

## 10. Întrebări pe care le-ai putea avea

**De ce nu punem noi noțiunile cu mâna?**
Pentru că apar mii pe an. Ideea e ca un om să verifice doar cazurile grele, nu să facă tot.

**De ce nu lăsăm doar AI-ul să decidă?**
Pentru că uneori greșește convingător. Logica îl prinde.

**De ce ascundem 20% și nu folosim direct noțiunile noi?**
Pentru că la noțiunile noi nu știm răspunsul corect. La cele ascunse îl știm, deci putem număra.

**Ce se întâmplă dacă AI-ul nu e sigur?**
Dacă nicio noțiune din CSO nu e destul de apropiată, sistemul nu propune nimic și spune „trimite la un om”. E mai bine așa decât să ghicească.

**E grav dacă rezultatele nu ies spectaculoase?**
Nu. Profesorul notează dacă am măsurat corect și am explicat cinstit. Un rezultat modest, bine explicat, e mai bun decât unul frumos, dar neverificat.

---

*Pentru detalii: `PLAN_SI_GHID.md` (planul comun și setup-ul) și `PENTRU_MEMBRUL_B.md` (partea Dariei).*
