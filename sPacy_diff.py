import spacy

#nlp = spacy.load("en_core_web_sm")
#nlp = spacy.load("en_core_web_md")
#nlp = spacy.load("en_core_web_lg")
nlp = spacy.load("en_core_web_trf")

#doc = nlp("Sundar Pichai announced new AI tools at Google in Mountain View on May 14.")
doc = nlp("Hello, my name is Antony CP. I am a currently doing Bachelor of Computer Science student at Anna University, graduating in 2027")


for ent in doc.ents:
    print(f"{ent.text:<15} -> {ent.label_}")

# Output:
# Sundar Pichai   -> PERSON
# Google          -> ORG
# Mountain View   -> GPE
# May 14          -> DATE