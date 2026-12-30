# Codice dell'elaborato

| File | Contenuto |
|---|---|
| `test_cifar10.m` | Prova di tempi e accuratezza su CIFAR-10 (MLP e CNN) |
| `test_infrared.m` | Prova di regressione logistica, MLP e CNN su InfraredSolarModules |
| `prepara_dati.m` | Funzione che scarica, pulisce e divide i dati; separa il test set |
| `cross_validation_infrared.m` | Scelta di λ, strati e ampiezza con 5-fold cross validation sul problema binario; richiede `prepara_dati.m` |

Gli script richiedono MATLAB con il Deep Learning Toolbox e scaricano da soli i dati.

## Codici di partenza

La cartella `docente/` contiene i codici mostrati a lezione da cui siamo partiti. È esclusa da git perché non sono di nostra proprietà.

| File | Autore | Che cosa abbiamo ripreso |
|---|---|---|
| `mln.m` | Andrea Cristofari, Università di Roma Tor Vergata | Architettura della rete multistrato (256 e 128 neuroni, ReLU, softmax), addestramento con `trainNetwork` e gradiente stocastico con momentum (mini batch da 64), calcolo dell'accuratezza |
| `processImagesMNIST.m` | Andrea Cristofari, versione modificata di un file di esempio MATLAB | Nessuna parte: legge il formato di MNIST ed è conservato perché serve a eseguire `mln.m` |

Sono state aggiunte da noi la lettura dei nuovi dataset, la rimozione dei duplicati, la divisione in training, validation e test set, la regressione logistica, la CNN e l'analisi degli errori per classe.
