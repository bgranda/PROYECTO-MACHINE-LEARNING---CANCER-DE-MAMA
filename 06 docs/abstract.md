# Can a computer guess how long a breast cancer patient will live? Barely.

*Beatriz Granda Arroyo · Machine Learning project*

When a woman is diagnosed with breast cancer, her medical team writes down a handful of facts: how big the tumour is, how many lymph nodes it has reached, how abnormal its cells look, whether it responds to hormones, and her age. The question behind this project was simple. If we feed only those facts to a machine learning model, can it estimate how many months she will survive afterwards? Think of a weather forecast: it can point in a direction, but it won't promise you sunshine.

## The data

We worked with 4,024 patients from SEER, a large US cancer registry, all diagnosed between 2006 and 2010 with one of the two most common types of breast tumour. The data was in decent shape: nothing missing, one repeated row and one typo in a column name. The one big decision was to remove the column saying whether each patient was alive or not. Nobody knows that on the day of diagnosis, and keeping it would have handed the answer to the model on a plate. We then set 20% of the patients aside, so the models could be tested on people they had never seen.

## What we tried

Five prediction methods, from a plain straight-line model to more elaborate ones (random forest, gradient boosting, XGBoost and a support vector machine), plus a separate technique that sorts patients into groups with similar profiles. We also built one new measure, the share of examined lymph nodes that contained cancer. It ended up being the most useful clue of all, followed by tumour size, number of affected nodes and age, which is more or less what doctors would expect.

## What we found

A typical patient in the data has about 73 months of follow-up. Our best model, XGBoost, misses by roughly 18 months on average and explains only about 6% of the differences between patients. The charts below are redrawn from the same comparison table the app shows.

![Average error of each model](imagenes/rmse_models.png)

![Share of patient differences explained by each model](imagenes/r2_models.png)

Look at how similar the bars are. The plain straight-line model scores 0.060, exactly where the fancy tuned XGBoost ends up, so a cleverer algorithm is not what is missing. We picked XGBoost as the final model because it came out marginally ahead among the tuned ones, but in practice it is a tie. The only bar that dips below zero is the first random forest, which brings us to the next point.

There was also a lesson in humility. Our first random forest scored very well on the patients it had learned from, and then did slightly worse than just guessing the average on new ones. It had memorised the cases instead of learning from them. Once we held it back, it dropped to the same 6% as everyone else, which is a much more honest number.

![Overfitting example](imagenes/overfitting.png)

## So what is going on?

Most likely the limit is in the data. Survival depends on things this dataset doesn't contain: which treatment the patient received and how she responded, the genetics of the tumour, other illnesses, her life outside the hospital. On top of that, the data mixes patients who died with patients who were still alive when the registry stopped following them, so the number we predict is closer to "expected follow-up time" than to real survival.

## The app

To keep the work from living only inside a notebook, we built a small web app with Streamlit. It has four screens: an introduction, the model comparison (the two charts above), a form where you type in a patient's details and get an estimate in months, and the conclusions. It even complains if you enter more positive lymph nodes than examined ones. It is a teaching tool and a prototype. With an average error of a year and a half, I would not trust its number for any real person.

## Where next

More useful data would be the first step: treatments and outcomes, and newer patients from more countries. After that, methods designed specifically for survival times, and perhaps a simpler question, such as whether a patient is at high or low risk, instead of a month count.

The project did not produce an accurate model, and we think that is worth saying plainly. What it does show is how to do this kind of work carefully, and how to recognise when the problem lies in the data and not in the technique.
