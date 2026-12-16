# Source of EComReviews-BD

EComReviews-BD, version 1 (published 1 July 2026).
Raiyan Fardin Haque, Afsin Sultana, Md Sabbir Hossain, Md. Arafat Hossain and Nishat Tasnim.
Mendeley Data. DOI: 10.17632/77dpfy4h9p.1

License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/

Both spreadsheets are unchanged from the Mendeley download; they were only moved out of the download's inner `EComReviews-BD/` folder.

- `Product_Reviews_Main.xlsx`: 19 sheets, one per product category, with 20,685 Daraz reviews in all. Only two columns are used: `Reviews`, the review as written (Bangla, Banglish or English), and `Sentiment` (1 = Positive, 0 = Neutral, -1 = Negative). The sheet name is the category. The other columns (marketplace, product, brand, price, rating and one column per product aspect) are not used.
- `Product_Reviews_ENGLISH.xlsx`: an English translation. It is not used, because its rows are not aligned with the main file.

`scripts/prepare_ecombd.py` builds `data/ecombd/` from `Product_Reviews_Main.xlsx`.
