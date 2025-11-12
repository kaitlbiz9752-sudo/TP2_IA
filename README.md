## Ce travaille réalisée par AITLBIZ Kaoutar


## Etudiante Master MDSIE 



## ENS Marrakech



## Voici le lien drive qui compose le dossier de mon travaille :


https://drive.google.com/drive/folders/1pqbykHwW5NxxN60WFttARfu6mjsLrZcB?usp=sharing


## TP — Pratique du NLP (Natural Language Processing)
**Objectifs pédagogiques**

À la fin de ce TP, vous serez capable de :

Nettoyer et prétraiter un texte (tokeniser, éliminer les stopwords, lemmatiser)

Représenter les mots sous forme numérique (Bag of Words, TF-IDF)

Appliquer une première analyse simple

Utiliser les bibliothèques : NLTK, spaCy, et scikit-learn


-------


## Partie 1 — Préparation de l’environnement
**Objectif**

Installer et importer les bibliothèques nécessaires.

**Étapes**

```python
pip install pandas nltk spacy scikit-learn
python -m spacy download en_core_web_sm

import nltk, spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Téléchargement des ressources NLTK
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Chargement du modèle linguistique
nlp = spacy.load("en_core_web_sm")
```

**Questions**

Quelle est la commande pour installer une bibliothèque ?
→ pip install nom_de_la_bibliotheque

Quelle est la différence entre NLTK et spaCy ?
→ NLTK est modulaire et académique, spaCy est rapide et orienté production.




------



## Partie 2 — Nettoyage du texte
**Objectif**

Normaliser un texte en supprimant la ponctuation et en le mettant en minuscules.

**Étapes**

```python
import re

text = "Hello World! NLP is AMAZING, isn't it?"
print("Avant :", text)

text_clean = text.lower()
text_clean = re.sub(r'[^\w\s]', '', text_clean)
print("Après :", text_clean)
```

**Questions**

Pourquoi mettre le texte en minuscules ?
→ Pour éviter de traiter "ChatGPT" et "chatgpt" comme deux mots différents.

Exemple avant/après :

Avant : Hello World! NLP is AMAZING.
Après  : hello world nlp is amazing




------




## Partie 3 — Tokenisation & Stopwords
**Objectif**

Découper le texte en mots et supprimer les mots vides.

**Étapes**


```python
from nltk.tokenize import wordpunct_tokenize
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_en = set(stopwords.words('english'))

df["tokens"] = df["clean_text"].apply(wordpunct_tokenize)
df["tokens_no_stop"] = df["tokens"].apply(lambda t: [w for w in t if w.lower() not in stop_en])
```

**Questions**

Que représentent les stopwords ?
→ Mots très fréquents sans valeur sémantique (ex. "the", "and", "is").

Quelle proportion est supprimée ?
→ Environ 30–40 % du texte.





-----




## Partie 4 — Lemmatisation
**Objectif**

Réduire les mots à leur forme de base (ex. running → run).

**Étapes**


```python
def lemmatize_tokens(tokens):
    doc = nlp(" ".join(tokens))
    return [tok.lemma_ for tok in doc]

df["lemmas"] = df["tokens_no_stop"].apply(lemmatize_tokens)
```

**Questions**

Différence entre stemming et lemmatisation ?
→ Stemming coupe la fin des mots, lemmatisation utilise la grammaire.

Pourquoi est-ce utile ?
→ Pour regrouper les formes d’un même mot (ex. “aime”, “aimer”, “aimait”).




------




## Partie 5 — Représentation Bag of Words (BoW)
**Objectif**

Convertir plusieurs phrases en vecteurs numériques à l’aide de CountVectorizer.

**Étapes**


```python
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd

docs = [
    "Le Barça gagne le match de football au Camp Nou",
    "Le film de science-fiction a gagné deux Oscars",
    "Le tennis est mon sport préféré"
]

bow = CountVectorizer()
X_bow = bow.fit_transform(docs)
vocab = bow.get_feature_names_out()
df_bow = pd.DataFrame(X_bow.toarray(), columns=vocab)
print(df_bow)
```



**AFFICHAGE**



<img width="1132" height="354" alt="image" src="https://github.com/user-attachments/assets/3c11ced4-506f-4a95-aa01-61f319c42ce0" />





**Questions**

Chaque colonne représente un mot du vocabulaire.

Les valeurs indiquent le nombre d’occurrences.

Limites : perte de sens, d’ordre, et contexte (“pas bon” ≠ “bon”).





-------




## Partie 6 — Représentation TF-IDF
**Objectif**

Valoriser les mots importants grâce à la pondération TF-IDF.

**Étapes**



```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(docs)
vocab_tfidf = tfidf.get_feature_names_out()

df_tfidf = pd.DataFrame(X_tfidf.toarray(), columns=vocab_tfidf)
print(df_tfidf.round(3))
```


**AFFICHAGE**




<img width="823" height="286" alt="image" src="https://github.com/user-attachments/assets/579a080f-72c0-4582-8a32-ab90e4dd90d7" />




**Questions**

Différence avec BoW : TF-IDF pondère les mots rares plus haut.

Les mots fréquents ont un poids faible car ils sont peu discriminants.

Exemple : en classification de documents, “football” a plus d’impact que “le”.


---------



### Exemple supplémentaire avec un dataset Kaggle

Après avoir importé un dataset (ex. *movie reviews*, *spam messages* ou *text summaries*),  
on peut appliquer le modèle **Bag of Words** sur les premières lignes du texte :

```python
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd

# Exemple avec un petit échantillon du dataset
sample_texts = df["text"].astype(str).head(5).tolist()

vectorizer = CountVectorizer()
X_bow = vectorizer.fit_transform(sample_texts)
vocab = vectorizer.get_feature_names_out()

# Affichage de la matrice BoW
print(pd.DataFrame(X_bow.toarray(), columns=vocab).head())
```


**AFFICHAGE**



<img width="767" height="371" alt="image" src="https://github.com/user-attachments/assets/0985e5a4-33d7-4a93-afcc-4d62f200c8f0" />




##  Résumé du pipeline NLP

| Étape | Action | Bibliothèque |
|:------|:--------|:--------------|
| **1** | Importer et installer les outils | NLTK, spaCy, scikit-learn |
| **2** | Nettoyer le texte | re / pandas |
| **3** | Tokeniser et retirer les stopwords | NLTK |
| **4** | Lemmatiser les mots | spaCy |
| **5** | Transformer en vecteurs (BoW, TF-IDF) | scikit-learn |
| **6** | Analyser ou classifier | scikit-learn |



-------


## Conclusion :

Ce TP illustre la chaîne de traitement complète d’un texte en NLP :

Prétraitement (nettoyage, tokenisation, lemmatisation)

Représentation numérique (BoW / TF-IDF)

Analyse ou classification simple (ex : détection de sentiment ou spam)

Ces étapes forment la base de tout pipeline NLP moderne.
