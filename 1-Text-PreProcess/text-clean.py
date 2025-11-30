# %% metinlerde bulunan fazla bolukların kaldırılması

text="Hellio,  Wirld!     2035  @%"

cleaned_text1=" ".join(text.split())

print(f"cleaned text: {cleaned_text1}")

# %% büyük küçük harf çevrimi

cleaned_text2=cleaned_text1.lower()
print(f"cleaned text2: {cleaned_text2}")

# %% noktalama işaretlerini kaldır
import string

cleaned_text3=cleaned_text2.translate(str.maketrans("","",string.punctuation)) # Noktalama işaretlerini kaldır

print(f"clenaed_text3 : {cleaned_text3}")


# %% Özel karakterleri kaldır @,#,$,*
import re

cleaned_text3 = cleaned_text3 + " #$%&  !"

cleaned_text4= re.sub(r"[^A-Za-z-0-9\s]","",cleaned_text3)

print (f"cleaned_text4 : {cleaned_text4}")


# %% Yazım hatalarını düzelt

from textblob import TextBlob 

cleaned_text5=TextBlob(cleaned_text4).correct() # yazım hatalarını düzeltir

print (f"cleaned_text5 : {cleaned_text5}")

cleaned_text5= "Deneme <div>2035</div>"


# %% html yada url etiketlerini kaldır.
from bs4 import BeautifulSoup

cleaned_text6=BeautifulSoup(cleaned_text5,"html.parser").getText()

print(f"cleaned_text6: {cleaned_text6}")