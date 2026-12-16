# Phase 14: Medium model (50k continuation)

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `89914/4995/4996`
- Initial validation loss: `1.308225`
- Best validation loss: `1.204010` at step `49000`
- Training reached the configured maximum of `50000` steps
- Best validation perplexity: `3.333`
- Best validation token accuracy: `76.32%`
- Held-out test loss: `1.168059`
- Held-out test perplexity: `3.216`
- Held-out test token accuracy: `76.58%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 11000 | 1.070035 | 1.306123 | 73.74% | 2.69e-05 |
| 12000 | 1.025288 | 1.299007 | 73.96% | 2.63e-05 |
| 13000 | 0.988346 | 1.294236 | 74.06% | 2.57e-05 |
| 14000 | 0.943234 | 1.292104 | 74.14% | 2.51e-05 |
| 15000 | 0.911675 | 1.286644 | 74.39% | 2.44e-05 |
| 16000 | 0.890422 | 1.288433 | 74.52% | 2.37e-05 |
| 17000 | 0.862055 | 1.283075 | 74.53% | 2.30e-05 |
| 18000 | 0.904002 | 1.271702 | 74.73% | 2.22e-05 |
| 19000 | 0.885770 | 1.271999 | 74.84% | 2.15e-05 |
| 20000 | 0.883039 | 1.264744 | 75.00% | 2.07e-05 |
| 21000 | 0.962610 | 1.249908 | 75.14% | 1.99e-05 |
| 22000 | 0.918061 | 1.247925 | 75.10% | 1.90e-05 |
| 23000 | 0.909698 | 1.241704 | 75.25% | 1.82e-05 |
| 24000 | 0.912153 | 1.238562 | 75.35% | 1.73e-05 |
| 25000 | 0.875925 | 1.236959 | 75.46% | 1.65e-05 |
| 26000 | 0.882519 | 1.229897 | 75.55% | 1.57e-05 |
| 27000 | 0.877918 | 1.227942 | 75.68% | 1.48e-05 |
| 28000 | 0.846527 | 1.227538 | 75.68% | 1.40e-05 |
| 29000 | 0.860654 | 1.222509 | 75.74% | 1.31e-05 |
| 30000 | 0.849511 | 1.222040 | 75.80% | 1.23e-05 |
| 31000 | 0.834124 | 1.221890 | 75.83% | 1.15e-05 |
| 32000 | 0.828875 | 1.217276 | 75.88% | 1.08e-05 |
| 33000 | 0.821229 | 1.216960 | 75.94% | 1.00e-05 |
| 34000 | 0.818542 | 1.214239 | 75.97% | 9.27e-06 |
| 35000 | 0.815286 | 1.213476 | 75.99% | 8.57e-06 |
| 36000 | 0.800570 | 1.211577 | 76.05% | 7.90e-06 |
| 37000 | 0.801915 | 1.210983 | 76.03% | 7.26e-06 |
| 38000 | 0.803753 | 1.210315 | 76.10% | 6.66e-06 |
| 39000 | 0.784061 | 1.210032 | 76.17% | 6.10e-06 |
| 40000 | 0.791018 | 1.208707 | 76.18% | 5.58e-06 |
| 41000 | 0.787874 | 1.208368 | 76.21% | 5.10e-06 |
| 42000 | 0.779149 | 1.207729 | 76.19% | 4.67e-06 |
| 43000 | 0.772969 | 1.207304 | 76.29% | 4.29e-06 |
| 44000 | 0.781645 | 1.206943 | 76.24% | 3.95e-06 |
| 45000 | 0.774058 | 1.205662 | 76.29% | 3.66e-06 |
| 46000 | 0.771792 | 1.205011 | 76.31% | 3.42e-06 |
| 47000 | 0.764127 | 1.206022 | 76.32% | 3.24e-06 |
| 48000 | 0.763791 | 1.205448 | 76.32% | 3.11e-06 |
| 49000 | 0.766426 | 1.204010 | 76.32% | 3.03e-06 |
| 50000 | 0.757185 | 1.204290 | 76.35% | 3.00e-06 |

## Fixed held-out samples

- EN: I feel uneasy in my father's presence.
  - Reference: `Ich fühle mich in der Gegenwart meines Vaters unwohl. <eos>`
  - Generated: `Ich fühle mich ungefährlich bei meinem Vater Gegenwart. <eos>`
- EN: Can you deliver that?
  - Reference: `Kannst du das überbringen? <eos>`
  - Generated: `Kannst du das liefern? <eos>`
- EN: Play Chopin for me.
  - Reference: `Spiel mir Chopin. <eos>`
  - Generated: `Spielen Sie für mich. <eos>`
- EN: One of the great mysteries of life is how a cat decides what to do next.
  - Reference: `Eines der größten Mysterien des Lebens ist, wie eine Katze entscheidet, was als Nächstes zu tun ist. <eos>`
  - Generated: `Einer der große Kontrolle ist es, wie man eine Katze für die nächsten Haltes tun kann. <eos>`
- EN: I had my hair cut at the barber's.
  - Reference: `Ich habe mir beim Barbier die Haare schneiden lassen. <eos>`
  - Generated: `Ich hatte meine Haare im Friseur schneiden lassen. <eos>`
- EN: Don't accuse him of that.
  - Reference: `Wirf ihm das nicht vor. <eos>`
  - Generated: `Verschwurf nicht ihn! <eos>`
- EN: He died of that disease.
  - Reference: `Er ist an dieser Krankheit gestorben. <eos>`
  - Generated: `Er starb an dieser Krankheit. <eos>`
- EN: In those days, few people could travel abroad.
  - Reference: `Damals konnten nur wenige Leute ins Ausland reisen. <eos>`
  - Generated: `In dieser Tagen konnten wenige Menschen im Ausland reisen. <eos>`
- EN: I canceled my hotel reservation.
  - Reference: `Ich stornierte meine Hotelreservation. <eos>`
  - Generated: `Ich habe mein Hotel abgesagt. <eos>`
- EN: She is a true witch!
  - Reference: `Sie ist wirklich eine Hexe! <eos>`
  - Generated: `Sie ist eine wahre Hexe! <eos>`
- EN: I come from England.
  - Reference: `Ich bin aus England. <eos>`
  - Generated: `Ich komme aus England. <eos>`
- EN: The extension of the summer vacation delighted the children.
  - Reference: `Da die Sommerferien verlängert wurden, freuten sich die Kinder. <eos>`
  - Generated: `Die Erfolg des Sommerferien erwenden die Kinder. <eos>`
- EN: The Atlantic Ocean separates America from Europe.
  - Reference: `Der Atlantik trennt Amerika von Europa. <eos>`
  - Generated: `Der Atlantik hat Amerika von Amerika ergrößt. <eos>`
- EN: It was in 1950 that he was born.
  - Reference: `Es war 1950, als er geboren wurde. <eos>`
  - Generated: `Es wurde 1945 geboren, dass er geboren wurde.`
- EN: He bought her some chocolates.
  - Reference: `Er hat ihr Pralinen gekauft. <eos>`
  - Generated: `Er hat ihr einige Mahlzeit gekauft. <eos>`
- EN: Does this bus go to the museum?
  - Reference: `Fährt dieser Bus zum Museum? <eos>`
  - Generated: `Fährt dieser Bus zum Museum? <eos>`
- EN: This is not witchcraft.
  - Reference: `Das ist keine Hexerei. <eos>`
  - Generated: `Das ist nicht der Planet. <eos>`
- EN: I will never change my mind.
  - Reference: `Ich werde meine Meinung nie ändern. <eos>`
  - Generated: `Ich werde meine Meinung nie ändern. <eos>`
- EN: I didn't study either of the languages.
  - Reference: `Ich lernte keine von diesen Sprachen. <eos>`
  - Generated: `Ich habe keine von beiden Sprachen gelernt. <eos>`
- EN: It says girls born under Cancer are 'daring'.
  - Reference: `Man sagt, dass Mädchen, die unter dem Zeichen Krebs geboren wurden, kühn sind. <eos>`
  - Generated: `Es sagt Mädchen unter Krebsfangs-Dasche" sind unter Krebsführer." <eos>`
- EN: I would like to thank you in advance for any help that you are able to give her.
  - Reference: `Ich möchte dir im Voraus für jedwede Hilfe danken, die du ihr zu geben vermagst. <eos>`
  - Generated: `Ich möchte dir gerne danken, dass du für irgendwie ihr in Gebieten kannst. <eos>`
- EN: You can swim, can't you?
  - Reference: `Du kannst doch schwimmen, oder? <eos>`
  - Generated: `Du kannst schwimmen, oder? <eos>`
- EN: I scribbled down his address in the back of my diary.
  - Reference: `Ich kritzelte seine Adresse auf die Rückseite meines Tagebuchs. <eos>`
  - Generated: `Ich habe seine Mengeleihen in der Adresse auf ein Tagebuch nieder geschlagen`
- EN: I bought a new bag.
  - Reference: `Ich kaufte eine neue Tasche. <eos>`
  - Generated: `Ich habe eine neue Tasche gekauft. <eos>`
- EN: Unfortunately, the food supplies gave out before the end of winter.
  - Reference: `Leider gingen die Nahrungsmittelvorräte vor Ende des Winters zu Ende. <eos>`
  - Generated: `Leider ist das Essen, bevor der vor dem Winter ausgegegeben ist. <eos>`
- EN: Why did he quit his job?
  - Reference: `Warum hat er diese Stelle aufgegeben? <eos>`
  - Generated: `Warum hat er seine Arbeit verlassen? <eos>`
- EN: It was yesterday that I met her.
  - Reference: `Ich habe sie gestern getroffen. <eos>`
  - Generated: `Ich war gestern, dass ich sie getroffen habe.`
- EN: I wrote down his address on a piece of paper.
  - Reference: `Ich schrieb seine Adresse auf ein Stück Papier. <eos>`
  - Generated: `Ich schrieb seine Adresse auf einer Aufsatz. <eos>`
- EN: With his crew stranded at sea, Christopher Columbus was able to save them from starvation by pulling 100 rabbits out of his hat.
  - Reference: `Als seine Crew strandete, konnte Christoph Columbus sie vor dem Hungertod retten, indem er 100 Kaninchen aus seinem Hut zauberte. <eos>`
  - Generated: `Mit seiner Rechnung aus dem Spielen angefangen, weil sie mit 100-Zug von 100 Jahren und retten konnte, um seine Klasse zu reichen.`
- EN: He loves singing.
  - Reference: `Er liebt es zu singen. <eos>`
  - Generated: `Er singt gerne. <eos>`

## Configuration

```json
{
  "num_examples": 99905,
  "train_fraction": 0.9,
  "valid_fraction": 0.05,
  "block_size": 128,
  "n_layer": 6,
  "n_head": 6,
  "n_embd": 384,
  "dropout": 0.1,
  "batch_size": 32,
  "eval_batch_size": 32,
  "learning_rate": 3e-05,
  "warmup_steps": 0,
  "min_learning_rate_ratio": 0.1,
  "weight_decay": 0.1,
  "max_steps": 50000,
  "eval_interval": 1000,
  "early_stopping_patience": 4,
  "gradient_clip": 1.0,
  "sample_count": 30,
  "seed": 7
}
```
