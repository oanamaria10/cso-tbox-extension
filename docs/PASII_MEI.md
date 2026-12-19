# Pașii mei (Oana)

## Unde suntem

- [x] Python 3.15 și testele locale
- [x] GitHub + repo-ul
- [x] Cont Azure for Students

Contul Databricks Free Edition nu îl folosim. Tot proiectul se face în Azure.

**Decizia:** lucrăm în cloud. Datele merg direct de pe internet în Azure, prin Data Factory. Pe laptop nu descarci nimic mare.

---

## Ce leagă ce

| Legătura | Când |
|---|---|
| Data Factory ↔ GitHub | acum (pasul 7) |
| Data Factory ↔ stocarea și seiful | acum (pașii 6 și 8) |
| Databricks (în Azure) ↔ GitHub și stocarea | imediat după pasul 10 |

---

## Pașii de acum: datele reale în Azure

Totul se face în **portal.azure.com**. Pune toate resursele în **aceeași regiune** (de exemplu West Europe). Dacă una nu e permisă pe contul de student, apare o eroare la creare: alege alta și folosește-o peste tot.

### 1. Resource group
Caută „Resource groups” → **Create** → nume `rg-tbox` → regiunea → **Review + create**.

### 2. Stocarea (ADLS)
1. Caută „Storage accounts” → **Create**.
2. Resource group `rg-tbox`, un nume unic (litere mici și cifre, de exemplu `tboxoana`), aceeași regiune, Redundancy: **LRS**.
3. Tab-ul **Advanced** → bifează **Enable hierarchical namespace**.
4. **Review + create**.
5. După creare: **Containers** → creezi 4 containere: `landing`, `bronze`, `silver`, `gold`.

### 3. Seiful pentru chei (Key Vault)
1. Caută „Key vaults” → **Create** → `rg-tbox`, un nume unic (de exemplu `kv-tbox-oana`), aceeași regiune → **Review + create**.
2. În Key Vault → **Access control (IAM)** → **Add role assignment** → rolul **Key Vault Secrets Officer** → Members: tu → **Review + assign**. Fără rolul ăsta nu poți adăuga chei, chiar dacă ești proprietara contului.

### 4. Cheia de la Kaggle
1. Pe kaggle.com: poza ta → **Settings** → secțiunea **API** → generezi un token. Kaggle îl arată o singură dată; începe cu `KGAT_`.
2. În Key Vault → **Objects** → **Secrets** → **Generate/Import** → Name: `kaggle-api-key` → Secret value: tokenul → **Create**.
3. Tokenul nu-l pui nicăieri altundeva: nici în chat, nici în fișierele proiectului.

### 5. Data Factory
Caută „Data factories” → **Create** → `rg-tbox`, un nume unic (de exemplu `adf-tbox-oana`), aceeași regiune. La tab-ul Git configuration bifează **Configure Git later** → **Review + create**.

### 6. Drepturile pentru Data Factory
Data Factory are un „cont de robot” (managed identity) cu același nume ca ea. Îi dai voie să scrie în stocare:

**Storage account** → Access control (IAM) → Add role assignment → **Storage Blob Data Contributor** → Members: *Managed identity* → *Data factory* → `adf-tbox-oana` → **Review + assign**.

Tokenul Kaggle nu-l citește Data Factory, ci Databricks, mai târziu. De aceea Data Factory nu are nevoie de acces la Key Vault.

### 7. Leagă Data Factory de GitHub
1. Deschide Data Factory → **Launch studio**.
2. În stânga: **Manage** (iconița cu trusă) → **Git configuration** → **Configure**.
3. Repository type: **GitHub** → intri cu contul tău personal și dai acces.
4. Repository: `cso-tbox-extension` · Collaboration branch: `main` · Publish branch: `adf_publish` · Root folder: `/adf`.
5. Debifează „Import existing resources” → **Apply**.

În **Author** (creionul din stânga) trebuie să apară pipeline-urile din repo.

### 8. Completează conexiunea la stocare
În **Manage → Linked services** → `ls_adls` → URL: `https://rgtboxddeproject.dfs.core.windows.net/` (numele contului tău de stocare) → **Test connection** → **Save**.

`ls_databricks` rămâne necompletat: îl facem după pasul 10.

### 9. Linkul pentru CSO
1. Pe **cso.kmi.open.ac.uk/downloads**, la **v.3.5**: clic dreapta pe **Download .csv** → **Copy link address**.
2. Păstrează doar partea de după `https://cso.kmi.open.ac.uk/`. Asta e valoarea pentru `cso_relative_url`.

Dacă linkul nu e un link direct către un fișier, sau descarcă un `.zip`, scrie-mi.

### 10. Descarcă ontologia CSO
1. În **Author** → **Pipelines** → `pl_00_download_only` → **Debug**.
2. Parametru: `cso_relative_url` = valoarea de la pasul 9 → **OK**.
3. Aștepți să apară **Succeeded** jos, în tab-ul Output.
4. Verifici în **Storage account → Containers → bronze**: trebuie să existe `cso/<data de azi>/`, cu fișierul înăuntru.

**arXiv** se descarcă după ce avem Databricks: un notebook ia datele de pe Kaggle cu tokenul tău și le pune direct în `bronze/arxiv/`, tot fără laptop. Kaggle a schimbat tipul de token, iar varianta asta e cea sigură.

---

## Costuri

Stocarea și descărcările de azi costă câțiva cenți. Ca să fii liniștită: **Cost Management → Budgets → Add** → buget de 50 $, cu alertă pe email.

---

## Imediat după pasul 10

Databricks în Azure, legat de GitHub și de stocare. Apoi rulăm notebook-urile pe datele reale.
