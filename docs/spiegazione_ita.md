# Come funziona Socrate (spiegazione breve in italiano)

## Cosa misuriamo
**TutorMoments** (Ai2) prende 520 momenti di lezioni vere di matematica, tagliati nel punto in cui un tutor
umano esperto ha fatto **scaffolding** (aiutare a fare un passo, senza dare la risposta) oppure **rigor**
(spingere lo studente a giustificare, verificare, generalizzare). 260 momenti per tipo.
Per ogni momento un **tutor LLM** riceve la conversazione fino al taglio e continua per 5 turni con uno
**studente simulato** (anche lui un LLM, in modalità *oracle*: sa come si è comportato lo studente vero).
Il tutor viene provato con due prompt: `plain` (tutor generico) e `scaffolding_rigor` (gli spiega le due mosse).

## Il giudice (3 passi, sempre un LLM)
1. **annotate**: legge solo i turni generati e scrive Situation / Action / Result.
2. **decompose**: spezza l'Action in frasi brevi (*facet*) e scrive a parte le frasi di **over-scaffolding**
   (il tutor aiuta troppo, fa lui il lavoro).
3. **structure**: dalle facet decide `scaffolding: sì/no` e `rigor: sì/no` → etichetta scaffolding / rigor /
   both / neither.

## Le metriche (più alto = meglio)
- **S**: tra i momenti con gold scaffolding, quota con etichetta scaffolding o both **e** senza over-scaffolding.
- **R**: uguale per i momenti rigor.
- **O** = 1 − quota di momenti con over-scaffolding.
Riferimento umano nell'articolo: S 0.46, R 0.18, O 0.50. Nell'articolo tutti i modelli migliorano con
`scaffolding_rigor`.

## Cosa abbiamo fatto noi
- **Riproduzione**: la Tabella 8 dell'articolo ricalcolata esattamente dai giudizi pubblicati (42 valori su 42).
- **Run con modelli aperti**: studente e giudice = GLM (`glm-5.3-flash`, gateway EURECOM); tutor = GLM,
  Llama 3.2 3B e Qwen2.5 3B (Ollama). Il codice Ai2 non è mai modificato: `scripts/run_benchmark.py` cambia
  solo i client a runtime.
- **Classificatore per il passo 3**: invece di chiedere all'LLM, un modello piccolo (TF-IDF + regressione
  logistica) impara la risposta del giudice dell'articolo da ~7.300 conversazioni già giudicate. È d'accordo
  con il giudice nell'87% dei casi e cambia S e R di meno di 0.015: per i numeri del benchmark basta.
  Si attiva con `STRUCTURE_CLASSIFIER=models/structure_clf_tfidf`.
- **Revisione delle conversazioni** (pilota, 10 momenti): perché `scaffolding_rigor` sembrava peggio di `plain`?
  - Per GLM era un **bug di parsing** nel passo 2. GLM doveva rispondere con un oggetto JSON e a volte scriveva
    `{"empty": true}`; il codice Ai2 leggeva *empty* e *True* come due frasi di over-scaffolding, quindi il
    momento falliva. Ora lo correggiamo in `run_benchmark.py`. Senza il bug: circa 9/10 plain e 8/10 SR.
  - Per i modelli da 3B l'effetto è vero: con il prompt SR provano a fare più scaffolding ma spiegano e fanno i
    calcoli loro (over-scaffolding). Qwen 3B copia anche il formato del transcript e sbaglia i conti.

## Regole
Niente chiavi su GitHub (stanno in `.env`). Niente conversazioni su GitHub o Hugging Face: sono sessioni con
minori. Si pubblicano solo id, etichette, metriche e descrizioni con parole nostre.

## Prossimi passi
Run su 50 momenti con il parser corretto; confronto classificatore vs giudice GLM sui nostri run;
Qwen 3.6 e Gemma 4 su tutti i 520 momenti sulle GPU EURECOM (Pasquale); poi i dati EURECOM.
