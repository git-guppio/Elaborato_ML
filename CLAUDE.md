# Elaborato di Machine Learning

Progetto di verifica finale per l'insegnamento di Machine Learning (Master Data Science, Università di Roma Tor Vergata).

Lo stato di avanzamento, le decisioni e i prossimi passi sono in [STATO.md](STATO.md): leggerlo a inizio sessione e aggiornarlo dopo ogni avanzamento o decisione.

## Requisiti (da `progetto.pdf`)

- Costruire un modello di apprendimento **supervisionato**, tra quelli visti a lezione, su uno o più dataset.
- Implementazione a scelta tra:
  - codice proprio, addestrato con uno dei metodi di ottimizzazione visti a lezione;
  - software esistente scaricabile dalla rete.
- I dataset possono essere scaricati dalla rete.
- Gruppi da 1 a 3 persone.
- Scadenza: 15 gennaio 2027.
- Consegna: relazione di poche pagine, inviata al docente per email, che descriva brevemente:
  1. il tipo di modello scelto;
  2. la procedura per la scelta dei parametri;
  3. i commenti sui risultati ottenuti.

## Argomenti visti a lezione

- **Modelli supervisionati:** minimi quadrati (regolarizzazione L2 e lasso), regressione logistica (binaria e multiclasse), support vector machine, reti neurali (multistrato, convoluzionali, ricorrenti).
- **Ottimizzazione:** metodo del gradiente (line search, passo costante, passo decrescente), gradiente stocastico e mini batch.
- **Scelta dei parametri:** k-fold cross validation, test set separato.
- **Fonti di dataset:** UCI Machine Learning Repository, LIBSVM.

K-means è stato trattato, ma è non supervisionato: non soddisfa la traccia.

## Struttura

| Percorso | Contenuto | In git |
|---|---|---|
| `Elaborato/codice/` | Codice degli esperimenti in MATLAB; elenco in `README.md` | sì |
| `Elaborato/codice/docente/` | Codici del docente usati come base di partenza | no |
| `Elaborato/dati/` | Dataset scaricati (cartella creata al download) | no |
| `Elaborato/risultati/` | Grafici e tabelle generati dal codice | sì |
| `Elaborato/relazione/` | Relazione in LaTeX | sì |
| `Codici Matlab/` | Esempi del docente | no |
| `Slide/` | Slide del corso | no |
| `Trascrizioni/` | Trascrizioni delle lezioni; sintesi in `Markdown/` | no |
| `progetto.pdf` | Traccia del progetto | no |

Per cercare un argomento del corso, partire da `Trascrizioni/Markdown/`: le trascrizioni complete sono lunghe e contengono errori di riconoscimento vocale.

## Ambiente

- MATLAB Online per gli esperimenti (non installato sul PC).
- Python 3.13 in `.venv`, solo per controlli ausiliari; su Windows usare `.\.venv\Scripts\python.exe`.
- LaTeX: MiKTeX con `pdflatex` (niente `latexmk`: manca Perl). LaTeX Workshop è configurato in `.vscode/settings.json` e compila al salvataggio. Da terminale: `pdflatex relazione` due volte, dentro `Elaborato/relazione/`.
- Remoto git: `origin` → https://github.com/git-guppio/Elaborato_ML.git, branch `main`.
- Il materiale del corso preesistente è escluso da `.gitignore` file per file: non aggiungerlo a git. Se uno di quei file viene rinominato o spostato, aggiornare il percorso nel `.gitignore`.

## Dettagli da definire

- Componenti del gruppo: una persona (per ora)
- Dataset: InfraredSolarModules (ramo `matlab-infrared`)
- Modello: confronto tra regressione logistica, rete multistrato e CNN
- Linguaggio e librerie: MATLAB Online con Deep Learning Toolbox. Claude non può eseguire MATLAB: l'utente lancia gli script e riporta i risultati
- Formato della relazione: LaTeX, compilata in PDF
