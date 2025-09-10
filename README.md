# RAG
Use case for RAG, Embeddings storage solution &amp; SLM for Q/A dedicated for final user


```mermaid
flowchart TD
    A([Entrée: paramètres]) --> Sub1

    subgraph Sub1 [Pré-traitement PDF]
        B[Étape 1: Extraction du texte par page]
        C[Étape 2: Extraction du text par ligne]
        D[Étape 3: Séparation du text par structure : Titre, Espaces, saut de ligne, ...etc]
        B --> C --> D
    end

    Sub1 --> E{debug ?}
    E -->|Oui| F[Imprimer stats éléments]
    E -->|Non| H

    F --> H[Étape 4: chunk_elements]

    H --> I{debug ?}
    I -->|Oui| J[Imprimer stats chunks]
    I -->|Non| L

    J --> L([Sortie: chunks, elements])
    I --> L


    %% Nouveau bloc stockage & index
    L --> Sub2

    subgraph Sub2 [Stockage & Index : lexical]
        M[Étape 5: Initialisation de DuckDBIndex]
        N[Étape 6: Ajout ou mise à jour du document]
        O[Étape 7: construire un index lexical **type moteur de recherche** pour ce document]
        M --> N --> O
    end


```
