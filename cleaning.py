def clean(x):
    import spacy
    nlp = spacy.load("en_core_web_md")
    doc = nlp(x)
    word=[]
    for token in doc:
        if (token.is_stop==False) and (token.is_alpha) and (token.is_digit==False) and (token.is_punct==False):
            word.append(token.lemma_.lower())
    return " ".join(word)
