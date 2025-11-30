"""
    Öneri sistemi
    user: kullanıcı
    item: ürünler
    rating: ürün puanları
"""

#import libraries
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding,Flatten,Dot,Dense
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings("ignore")


# veriseti
user_ids=np.array([0,1,2,3,4,0,1,2,3,4])
item_ids=np.array([0,1,2,3,4,1,2,3,4,5])
ratings= np.array([5,4,3,2,1,4,5,3,2,1])


# split train-test
user_id_train, user_id_test, item_id_train, item_id_test, rating_train,rating_test=train_test_split(user_ids,item_ids,ratings, test_size=0.2,random_state=42)



# create NN
def create_model(num_users,num_items,embedding_dim):
    
    # input katmanı
    user_input=Input(shape=(1,), name="user")
    item_input=Input(shape=(1,),name ="item")
    
    # embedding katmanı
    user_embeding=Embedding(input_dim=num_users, output_dim=embedding_dim,name="user_embeding")(user_input)
    item_embedding=Embedding(input_dim=num_items, output_dim=embedding_dim,name="item_embeding")(item_input)
    
    # vektörleri düzleştir
    
    user_vecs=Flatten()(user_embeding)
    item_vecs=Flatten()(item_embedding)
    
    dot_product=Dot(axes=1)([user_vecs,item_vecs])
    
    output=Dense(1)(dot_product)
    
    
    model=Model(inputs=[user_input,item_input] , outputs=output)
    model.compile(optimizer=Adam(learning_rate=0.01), loss="mean_squared_error" )
    return model
    
    
    
# train and test

number_of_users=5
number_of_items=6  # item_ids: 0-5 arası, toplam 6 farklı item
embeding_dim=8
model=create_model(number_of_users,number_of_items,embeding_dim)
model.fit([user_id_train,item_id_train],rating_train,epochs=100,verbose=1,validation_split=0.1)


# test
loss=model.evaluate([user_id_test,item_id_test],rating_test)

print(f"test : {loss}")


user_id=np.array([0])
item_id=np.array([0])

prediction=model.predict([user_id,item_id])

print (f"predicted rating for user {user_id[0]} , item : {item_id[0]} and score: {prediction[0][0]:.2f} ")
