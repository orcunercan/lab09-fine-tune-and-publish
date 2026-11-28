# Should we fine-tune a model to sort support tickets?

## The result

At 300 training examples, full fine-tuning of DistilBERT reached a mean
validation accuracy of 0.901 (range 0.888 to 0.908 over three seeds), against
0.868 (0.862 to 0.871) for the best baseline, TF-IDF with logistic regression.
On the test rows, scored once, the fine-tuned model reached 0.896 accuracy and
0.899 macro F1, and TF-IDF 0.838 and 0.837.

## Where fine-tuning helped, and where it did not

The learning curve (`reports/learning_curve.png`) shows three things:

- At 50 examples, fine-tuning did not clearly win. The full model averaged 0.682
  and TF-IDF 0.667, but the full model ranged from 0.608 to 0.804 across seeds,
  so the ranges overlap and I cannot say it is better.
- From 150 examples on, the full model was ahead in every seed: 0.874 against
  0.825 at 150, and 0.901 against 0.868 at 300. The gap is about three to five
  points.
- Training only the head never beat TF-IDF. It stopped improving after 150
  examples, at 0.799, and stayed there at 300.

## Why I think so

1. **Too few examples for a large model.** With 50 messages, the full model has
   67 million weights to adjust, and the result depended heavily on which 50
   were drawn. I checked this through the seed ranges: the widest range in the
   table is the full model at 50 examples (0.20 wide), and it narrows to 0.02 at
   300.
2. **A frozen body cannot adapt.** With the body frozen, only the small head
   learns, so the model can only reuse general English features. I checked the
   epoch log: the head-only model levelled off by epoch 6 at every size, so more
   epochs would not have helped. A higher learning rate might, and I did not
   test that.
3. **Labels that cannot be known.** About one message in eight is vague ("I need
   help with my last ride"), so no method can be right on all of them. This sets
   a ceiling a little below 0.90, and the best model is already near it.

## My own 40 messages

On the 40 messages I wrote myself, the fine-tuned model scored 0.775 and TF-IDF
0.725, about 0.12 lower than on the test rows for both. The generated messages
repeat a few sentence patterns, so they flatter both models. The model's lead
held, but with 40 messages the gap is only two messages.

## Recommendation

If the team can label about 150 or more messages, use the fully fine-tuned
model: it was ahead at every seed from 150 examples on. With fewer labels, use
TF-IDF, which is as good, trains in under a second and is easier to explain.
What would change this: if the real messages were much longer or more varied
than these, the fine-tuned model's advantage would likely grow, and the
recommendation would hold at smaller sizes too.

## What this evidence cannot tell you

All training text was invented. The test scores come from one seed at one size,
and my 40 messages are too few to measure a gap precisely. How the model behaves
on real customer messages is unknown until it is tried on some.