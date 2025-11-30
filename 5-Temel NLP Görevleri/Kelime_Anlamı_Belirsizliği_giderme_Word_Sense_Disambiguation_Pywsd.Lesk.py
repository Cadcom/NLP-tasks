from pywsd.lesk  import simple_lesk, adapted_lesk, cosine_lesk
import nltk
nltk.download('averaged_perceptron_tagger_eng')


sentences=[
    "I go to the bank to deposite money",
    "The river bank is flooded after the heavy rain"
    ]

word="bank"

for s in sentences:
    print(f"Sentence : {s}")
    sense_simple_lesk=simple_lesk(s, word)
    sense_adapted_lesk=adapted_lesk(s, word)
    sense_cosine_lesk=cosine_lesk(s, word)
    
    print (f"Simple Lesk : {sense_simple_lesk.definition() }")
    print (f"Adapted Lesk : {sense_adapted_lesk.definition() }")
    print (f"Cosine Lesk : {sense_cosine_lesk.definition() }")
    print()
    
"""
Sentence : I go to the bank to deposite money (banka)
Simple Lesk : a financial institution that accepts deposits and channels the money into lending activities
Adapted Lesk : a financial institution that accepts deposits and channels the money into lending activities
Cosine Lesk : a container (usually with a slot in the top) for keeping money at home

Sentence : The river bank is flooded after the heavy rain (banka)
Simple Lesk : sloping land (especially the slope beside a body of water)
Adapted Lesk : sloping land (especially the slope beside a body of water)
Cosine Lesk : a supply or stock held in reserve for future use (especially in emergencies)
"""