# Præsentationsguide (~8 min + spørgsmål)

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

## Tidsplan (~8 min)

| Tid | Slide | Budskab i én sætning |
|---|---|---|
| 0:00 | 1 Titel | At kalde modellen er 40 linjer; det svære er alt det omkring. |
| 0:20 | 2 Arkitektur | Torch kører i én tråd bag en kø, så batching og back-pressure følger med. |
| 1:05 | 3 Korrekthed | De farlige fejl returnerer 200; prefix og truncation kan ikke glemmes. |
| 1:45 | 4 Fejl, logs, metrics | Ét fejlformat, ingen persondata, inference- vs. kø-tid. |
| 2:25 | **5 Demo** | Live, ~3 min (se nedenfor). |
| 5:25 | 6 Performance | ~4× throughput, målt; og historien om at måle måleren. |
| 6:05 | 7 Ekstra | Cache + eval-gated kvantisering · korrektheds-canary · vektorrum må ikke blandes. |
| 7:05 | 8 Opsummering | Tests/CI, næste skridt → spørgsmål. |

Der er ~2 min luft til 10 min. Hvis demoen trækker ud, så tag slide 7 på 30 sekunder: kun de fede punkter.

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

## Demo (~3 min)

1. **Swagger `/docs`**: fold `POST /v1/embed` ud. Vis feltbeskrivelserne (`input_type`,
   `truncate`) og fejlkoderne. *Try it out* med eksemplet → 200, 1024 dimensioner.
2. **Terminal, `scripts/demo.sh`** (Enter mellem trin):
   * Trin 1: `/v1/models` viser pinnet revision, `cuda`, `float16`.
   * Trin 3, cross-lingual søgning. Forventet:
     * "What happens if I can no longer work due to illness?" → **Invaliditetsdækning** (0.800)
     * "Ab welchem Alter bekomme ich die dänische Volksrente?" → **Folkepensionsalderen** (0.856)
     * "Hvor længe får jeg udbetalt min ratepension?" → **Ratepension** (0.919)
   * Trin 4a: tom tekst + `"normalise"`-tastefejl → 422 med begge fejl og `request_id`.
   * Trin 4b/4c: ~1000 tokens med `truncate=false` → `input_too_long`; med default → 200 og
     `usage.truncated: [1]`.
   * Trin 5: `/metrics` viser 422'erne under `embed_errors_total{code=...}`.
   * Trin 6: canary → `"ok"`.
3. **Bonus hvis tid:** vis serverloggen og find request-id'et fra 4a; samme id i svaret og i loggen.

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
