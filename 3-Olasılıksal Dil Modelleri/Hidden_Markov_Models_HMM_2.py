# import

import nltk
from nltk.tag import hmm

from nltk.corpus import conll2000


# gerekli veri setini içeriye aktar.
nltk.download("conll2000")

train_data=conll2000.tagged_sents("train.txt")
test_data=conll2000.tagged_sents("test.txt")

print (f"Train data : {train_data[:1]}")
# train hmm,

trainer=hmm.HiddenMarkovModelTrainer()
hmm_tagger_model=trainer.train(train_data)

# yeni cümle ve test evaluation
test_sentence="I like going to school".split()


hmm_result=hmm_tagger_model.tag(test_sentence)

