# Præsentationsguide (~6½ min + spørgsmål)

Slides: [`presentation.html`](presentation.html). Åbn i en browser: `←/→` navigér, `N` talernoter,
`P` talervindue, `F` fuldskærm, `Ctrl+P` → PDF.

**Talernoter.** Hver slide har et kort manuskript med starttid og varighed. Grøn kursiv er
overgangen til næste slide; gul er backup (svar på oplagte spørgsmål), som ikke skal siges.
Manuskriptet tager ca. 4½ min plus 3 min demo. De fede sætninger er det, der skal med, hvis
tiden presser.

**Ved skærmdeling** (Teams/Zoom): del kun slide-vinduet/fanen og tryk `P`. Talervinduet åbner i
et separat vindue med noter, ur (klik for at nulstille) og næste slide, og piletasterne virker
også derfra. `Udskriv alle noter` giver en papirudgave som backup. `N` viser noterne *på* sliden,
så brug kun den, når du ikke deler skærm.

## Tidsplan (~6½ min)

| Tid | Slide | Budskab i én sætning |
|---|---|---|
| 0:00 | 1 Titel | At kalde modellen er 40 linjer; det svære er alt det omkring. |
| 0:20 | 2 Arkitektur | Torch kører i én tråd bag en kø, så batching og back-pressure følger med. |
| 1:05 | 3 Korrekthed | De farlige fejl returnerer 200; prefix og truncation kan ikke glemmes. |
| 1:45 | 4 Fejl, logs, metrics | Ét fejlformat, ingen persondata, inference- vs. kø-tid. |
| 2:25 | **5 Demo** | Live, ~3 min ([trin for trin](#demo-trin-for-trin-3-min)). |
| 5:25 | 6 Performance | ~4× throughput, målt; og historien om at måle måleren. |
| 6:05 | 7 Opsummering | Tests/CI, næste skridt → spørgsmål. |

Slidet om de tre ekstra spørgsmål ligger som **ekstra-slide efter opsummeringen** og tælles ikke med (der står „Ekstra“ i hjørnet). Spørger de til hurtigere inferens, alarmer eller flere modeller, så tryk → fra opsummeringen.

## Før præsentationen (tjekliste)

```bash
cd embedding-api
LD_LIBRARY_PATH=/run/opengl-driver/lib uv run embedding-api   # NixOS + GPU; ellers bare: uv run embedding-api
curl -s localhost:8000/health/ready                            # {"status":"ready"}
```

* Faner klar: slides (fuldskærm), `localhost:8000/docs`, GitHub-repoet.
* Terminal med stor font, i repo-mappen, klar til `scripts/demo.sh`.
* **Internet kræves til Swagger UI** (henter JS/CSS fra et CDN). Uden net: vis `/openapi.json`
  og brug `scripts/demo.sh`, som kun kræver curl.
* Kør `scripts/demo.sh` én gang før mødet; det varmer også GPU'en op.

## Demo trin for trin (~3 min)

Tallene nedenfor er fra en rigtig kørsel (GPU). På CPU er scorerne de samme, kun svartiderne er højere.

**Opsætning før mødet**

1. Terminal A (serveren, logs gemmes også i en fil):
   `LD_LIBRARY_PATH=/run/opengl-driver/lib uv run embedding-api 2>&1 | tee /tmp/api.log`
2. Terminal B (repo-mappen, stor font): `curl -s localhost:8000/health/ready` → `{"status":"ready"}`.
   Kør `scripts/demo.sh` én gang for at varme op, og ryd så skærmen med `clear`.
3. Browser: `localhost:8000/docs` i en fane ved siden af slides.

**1. Swagger UI** (`/docs`, ~40 s)
* Fold `POST /v1/embed` ud. Peg på `input_type` (query/passage), `truncate` og listen af
  svarkoder: 200, 401, 404, 413, 422, 503, 504.
* *Try it out* → *Execute* med det udfyldte eksempel (dansk + engelsk spørgsmål).
  Forventet: **200**, `"dimensions": 1024`, `"usage": {"prompt_tokens": 22, "truncated": []}`.
* Sig: *„Swagger genereres fra de samme Pydantic-modeller, som validerer requests, så
  dokumentationen kan ikke glide væk fra koden.“*

**2. Hvad kører?** (terminal B: `scripts/demo.sh`, trin 1, ~10 s)
* `/v1/models` viser revision `3d7cfbd…`, `"device": "cuda"`, `"dtype": "float16"`.
* Sig: *„Man kan altid se præcis hvilken model og revision, der kører; den er pinnet.“*
* Trin 2 (embed) er det samme som i Swagger: tryk bare Enter.

**3. Cross-lingual søgning** (trin 3, ~40 s)
* Fire danske tekster: folkepension, ratepension, invaliditetsdækning og en om kaffe (støj).
* Forventet, bedste match først:
  * EN „What happens if I can no longer work due to illness?“ → **Invaliditetsdækning, 0.800**
  * DE „Ab welchem Alter bekomme ich die dänische Volksrente?“ → **Folkepensionsalderen, 0.856**
  * DA „Hvor længe får jeg udbetalt min ratepension?“ → **Ratepension, 0.919**
* Sig: *„Ingen oversættelse: engelske og tyske spørgsmål finder de danske svar, fordi alle
  sprog ligger i samme vektorrum. Klienten siger query eller passage; API'et sætter E5's prefix på.“*

**4. Fejl** (trin 4a-4c, ~40 s)
* 4a: blank tekst + tastefejlen `"normalise"` → **422 `validation_error`** med *begge* fejl i
  ét svar. Peg på `request_id`, og at den blanke tekst ikke sendes retur.
* 4b: ~1000 tokens med `"truncate": false` → **422 `input_too_long`**, `"tokens": 1085, "max_tokens": 512`.
* 4c: samme tekst med default → **200**, `"truncated": [1]`.
* Sig: *„Truncation sker aldrig lydløst: enten afvist, eller rapporteret i svaret.“*

**5. Samme request-id i loggen** (~15 s)
* Kopiér `request_id` fra 4a og kør i terminal B: `grep <id> /tmp/api.log`
* Forventet: to JSON-linjer, `"msg": "validation failed"` og access-loggen med `"status": 422`.
* Sig: *„Supporten kan gå fra en fejlbesked direkte til loglinjerne, og der står ingen kundetekst i loggen.“*

**6. Metrics og canary** (trin 5-6, ~20 s)
* `/metrics`: `embed_errors_total{code="validation_error"} 1` og `{code="input_too_long"} 1`,
  `embed_truncated_texts_total 1`, `embed_model_info{…revision…}`.
* Canary → `{"canary": "ok", …}`.
* Sig: *„Canary'en tester ikke om servicen svarer, men om den svarer rigtigt. Den kører hvert
  minut i drift og i CI mod Docker-imaget.“*

Tilbage til slides (slide 6, performance).

**Hvis noget går galt**
* **Swagger-siden er blank:** den henter JS/CSS fra et CDN og kræver internet. Spring direkte til
  `scripts/demo.sh`, som kun bruger curl.
* **`/health/ready` giver 503:** modellen loader stadig (det tager 5-10 s). Vent, og sig, at det er
  readiness-proben, der virker.
* **GPU'en driller:** genstart uden `LD_LIBRARY_PATH`; serveren falder selv tilbage til CPU.
  Scorerne er de samme, svarene bare langsommere (~110 ms).
* **Tiden er knap:** spring trin 5 (loggen) og metrics over, og vis kun canary'en.

## Sandsynlige spørgsmål, og korte svar

**Hvorfor ikke bare sentence-transformers?**
Det ville virke. Men med transformers direkte er hvert trin fra model-kortet eksplicit
(~40 linjer), og jeg styrer dtype, token-tælling og batching. Verificeret mod referencen:
cosine 1.00000.

**Hvorfor én worker? Hvordan skalerer det?**
Hver worker loader sin egen 2,2 GB-kopi og konkurrerer om GPU'en. Én proces = én model = én
inference-tråd, og så skaleres der horisontalt med replicas (HPA på `embed_queue_depth` / p95).

**Hvad sker der ved overbelastning?**
Køen er begrænset i antal tekster. Når den er fuld, får klienten 503 + `Retry-After` med det
samme i stedet for en timeout efter 30 s. Fail fast, og alarmen `EmbeddingLoadShedding` siger,
at der skal skaleres ud.

**Hvorfor 0 ms batching-vindue?**
Målt: 5 ms fordoblede latency for enkelt-requests og gav næsten intet under load, fordi requests
alligevel hober sig op, mens GPU'en regner. Vinduet er stadig en config-knap til bulk-jobs.

**Er benchmark-tallene til at stole på?**
Relativt, ja; absolut afhænger de af maskinen. Første forsøg var klient-bundet (Python-klient,
240 req/s); det så jeg på server-metrics (batch-størrelse 1,8). Med `oha` og OFF/ON kørt lige
efter hinanden: 3,4-4,5× på en rolig maskine og 5,6-6,6× på en tungt belastet.

**Kvantisering / ONNX?**
Typisk 2-3× på CPU, men det ændrer vektorerne. Det skal besluttes på en recall-eval på vores
egne danske data, og så er det bare endnu en `EmbeddingModel`-backend.

**Hvordan opdager I fejl før brugerne?**
Burn-rate-alarmer på symptomer (5xx, p95) plus en canary, der tjekker at svarene er *rigtige*.
Et forkert modelskift giver 200 OK, så error-metrics alene fanger det ikke.

**Hvad med at skifte model senere?**
Vektorer fra forskellige modeller eller revisioner kan ikke sammenlignes. Gem model + revision
pr. vektor; et skift er en re-index-migrering (kør side om side, backfill, skift alias).

**Sikkerhed?**
Valgfri API-nøgler (konstant-tids-sammenligning). I produktion: Entra ID/OAuth2 i API-gatewayen,
kvoter pr. klient, ingen CORS, og ingen kundetekst i logs eller fejlbeskeder (GDPR).

**Hvad ville du gøre med en uge mere?**
Dansk retrieval-eval i CI, content-hash-cache (Redis), OpenTelemetry-tracing, Helm-chart med
HPA, og ONNX/INT8 eller TEI bag samme kontrakt, hvis eval'en tillader det.

**Docker-imaget er 3,6 GB, er det ikke stort?**
Modellen er 2,2 GB af det. Bevidst valg: hermetisk, ingen download ved opstart, pinnet
revision, hurtig og forudsigelig cold start. Alternativ: vægte på et delt volume / init-container.
