# Phase 14: Small model (50k continuation)

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `89914/4995/4996`
- Initial validation loss: `1.553985`
- Best validation loss: `1.411982` at step `50000`
- Training reached the configured maximum of `50000` steps
- Best validation perplexity: `4.104`
- Best validation token accuracy: `71.89%`
- Held-out test loss: `1.377093`
- Held-out test perplexity: `3.963`
- Held-out test token accuracy: `72.28%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 11000 | 1.427267 | 1.551949 | 69.16% | 2.69e-05 |
| 12000 | 1.388514 | 1.541487 | 69.41% | 2.63e-05 |
| 13000 | 1.361086 | 1.536870 | 69.43% | 2.57e-05 |
| 14000 | 1.323588 | 1.531672 | 69.53% | 2.51e-05 |
| 15000 | 1.297112 | 1.519587 | 69.81% | 2.44e-05 |
| 16000 | 1.292465 | 1.519148 | 69.88% | 2.37e-05 |
| 17000 | 1.271298 | 1.511837 | 70.00% | 2.30e-05 |
| 18000 | 1.304199 | 1.501263 | 70.18% | 2.22e-05 |
| 19000 | 1.286905 | 1.496816 | 70.35% | 2.15e-05 |
| 20000 | 1.284845 | 1.490544 | 70.48% | 2.07e-05 |
| 21000 | 1.333251 | 1.478139 | 70.58% | 1.99e-05 |
| 22000 | 1.301404 | 1.473805 | 70.67% | 1.90e-05 |
| 23000 | 1.297435 | 1.468075 | 70.80% | 1.82e-05 |
| 24000 | 1.294341 | 1.462792 | 70.82% | 1.73e-05 |
| 25000 | 1.264572 | 1.459615 | 70.94% | 1.65e-05 |
| 26000 | 1.269907 | 1.453473 | 70.98% | 1.57e-05 |
| 27000 | 1.268262 | 1.448922 | 71.12% | 1.48e-05 |
| 28000 | 1.240059 | 1.447730 | 71.14% | 1.40e-05 |
| 29000 | 1.258107 | 1.442398 | 71.18% | 1.31e-05 |
| 30000 | 1.243014 | 1.440488 | 71.33% | 1.23e-05 |
| 31000 | 1.233116 | 1.437059 | 71.37% | 1.15e-05 |
| 32000 | 1.222678 | 1.433751 | 71.46% | 1.08e-05 |
| 33000 | 1.220210 | 1.432075 | 71.53% | 1.00e-05 |
| 34000 | 1.220900 | 1.429321 | 71.56% | 9.27e-06 |
| 35000 | 1.215902 | 1.428095 | 71.55% | 8.57e-06 |
| 36000 | 1.204656 | 1.426428 | 71.57% | 7.90e-06 |
| 37000 | 1.204801 | 1.424758 | 71.62% | 7.26e-06 |
| 38000 | 1.207483 | 1.421641 | 71.67% | 6.66e-06 |
| 39000 | 1.190239 | 1.421645 | 71.71% | 6.10e-06 |
| 40000 | 1.197415 | 1.419462 | 71.75% | 5.58e-06 |
| 41000 | 1.191975 | 1.418476 | 71.73% | 5.10e-06 |
| 42000 | 1.189351 | 1.416883 | 71.81% | 4.67e-06 |
| 43000 | 1.175978 | 1.415596 | 71.82% | 4.29e-06 |
| 44000 | 1.190969 | 1.415434 | 71.85% | 3.95e-06 |
| 45000 | 1.183651 | 1.414965 | 71.80% | 3.66e-06 |
| 46000 | 1.178351 | 1.414126 | 71.83% | 3.42e-06 |
| 47000 | 1.175006 | 1.413048 | 71.85% | 3.24e-06 |
| 48000 | 1.173572 | 1.412903 | 71.88% | 3.11e-06 |
| 49000 | 1.174584 | 1.412248 | 71.92% | 3.03e-06 |
| 50000 | 1.166446 | 1.411982 | 71.89% | 3.00e-06 |

## Fixed held-out samples

- EN: I feel uneasy in my father's presence.
  - Reference: `Ich fühle mich in der Gegenwart meines Vaters unwohl. <eos>`
  - Generated: `Ich fühle mich in meinem Vater ein Gegenwart. <eos>`
- EN: Can you deliver that?
  - Reference: `Kannst du das überbringen? <eos>`
  - Generated: `Können Sie das liefern? <eos>`
- EN: Play Chopin for me.
  - Reference: `Spiel mir Chopin. <eos>`
  - Generated: `Spielen Sie Susan. <eos>`
- EN: One of the great mysteries of life is how a cat decides what to do next.
  - Reference: `Eines der größten Mysterien des Lebens ist, wie eine Katze entscheidet, was als Nächstes zu tun ist. <eos>`
  - Generated: `Einer der großen Läsidenten der Katze ist das, wie man nächstes, was auch nächstes tun hat. <eos>`
- EN: I had my hair cut at the barber's.
  - Reference: `Ich habe mir beim Barbier die Haare schneiden lassen. <eos>`
  - Generated: `Ich hatte meine Haare immer die Haare schneiden. <eos>`
- EN: Don't accuse him of that.
  - Reference: `Wirf ihm das nicht vor. <eos>`
  - Generated: `Verwiss ihn nicht mit dem Anwenden! <eos>`
- EN: He died of that disease.
  - Reference: `Er ist an dieser Krankheit gestorben. <eos>`
  - Generated: `Er starb von dieser Krankheit. <eos>`
- EN: In those days, few people could travel abroad.
  - Reference: `Damals konnten nur wenige Leute ins Ausland reisen. <eos>`
  - Generated: `In dieser Tage könnten die Leute dagegen, die Ausland reisen können`
- EN: I canceled my hotel reservation.
  - Reference: `Ich stornierte meine Hotelreservation. <eos>`
  - Generated: `Ich habe meine Reservierung abgesagt. <eos>`
- EN: She is a true witch!
  - Reference: `Sie ist wirklich eine Hexe! <eos>`
  - Generated: `Sie ist eine wahrung! <eos>`
- EN: I come from England.
  - Reference: `Ich bin aus England. <eos>`
  - Generated: `Ich komme aus England. <eos>`
- EN: The extension of the summer vacation delighted the children.
  - Reference: `Da die Sommerferien verlängert wurden, freuten sich die Kinder. <eos>`
  - Generated: `Die Ergebnis des Sommerferien verbracht die Kinder. <eos>`
- EN: The Atlantic Ocean separates America from Europe.
  - Reference: `Der Atlantik trennt Amerika von Europa. <eos>`
  - Generated: `Der Atlantik verdient Amerika von Amerika. <eos>`
- EN: It was in 1950 that he was born.
  - Reference: `Es war 1950, als er geboren wurde. <eos>`
  - Generated: `Es war in der Hand geboren. <eos>`
- EN: He bought her some chocolates.
  - Reference: `Er hat ihr Pralinen gekauft. <eos>`
  - Generated: `Er hat ihr einige Gegendkürz gekauft.`
- EN: Does this bus go to the museum?
  - Reference: `Fährt dieser Bus zum Museum? <eos>`
  - Generated: `Ist dieser Bus zum Museum? <eos>`
- EN: This is not witchcraft.
  - Reference: `Das ist keine Hexerei. <eos>`
  - Generated: `Das ist nicht in der Reihe. <eos>`
- EN: I will never change my mind.
  - Reference: `Ich werde meine Meinung nie ändern. <eos>`
  - Generated: `Ich werde mir nie meine Meinung ändern. <eos>`
- EN: I didn't study either of the languages.
  - Reference: `Ich lernte keine von diesen Sprachen. <eos>`
  - Generated: `Ich habe keinen auch über die Sprachen verweder. <eos>`
- EN: It says girls born under Cancer are 'daring'.
  - Reference: `Man sagt, dass Mädchen, die unter dem Zeichen Krebs geboren wurden, kühn sind. <eos>`
  - Generated: `Es sagt, dass unter der Krebsbildung von Amerika sind. <eos>`
- EN: I would like to thank you in advance for any help that you are able to give her.
  - Reference: `Ich möchte dir im Voraus für jedwede Hilfe danken, die du ihr zu geben vermagst. <eos>`
  - Generated: `Ich möchte dir für Ihnen für jeden Fall darum vergessen, dass ich ihr euch darüberreden könnte`
- EN: You can swim, can't you?
  - Reference: `Du kannst doch schwimmen, oder? <eos>`
  - Generated: `Du kannst schwimmen, nicht wahr? <eos>`
- EN: I scribbled down his address in the back of my diary.
  - Reference: `Ich kritzelte seine Adresse auf die Rückseite meines Tagebuchs. <eos>`
  - Generated: `Ich komme seine Bücke in meiner Bücke meiner Tagebuch nach. <eos>`
- EN: I bought a new bag.
  - Reference: `Ich kaufte eine neue Tasche. <eos>`
  - Generated: `Ich habe eine neue Tasche gekauft. <eos>`
- EN: Unfortunately, the food supplies gave out before the end of winter.
  - Reference: `Leider gingen die Nahrungsmittelvorräte vor Ende des Winters zu Ende. <eos>`
  - Generated: `Leider versorgt die Verölung, bevor der Ende des Winter vor dem Winter zu sein. <eos>`
- EN: Why did he quit his job?
  - Reference: `Warum hat er diese Stelle aufgegeben? <eos>`
  - Generated: `Warum hat er seine Arbeit aufgehört? <eos>`
- EN: It was yesterday that I met her.
  - Reference: `Ich habe sie gestern getroffen. <eos>`
  - Generated: `Gestern habe ich sie gestern getroffen. <eos>`
- EN: I wrote down his address on a piece of paper.
  - Reference: `Ich schrieb seine Adresse auf ein Stück Papier. <eos>`
  - Generated: `Ich schrieb seine Adresse auf einem Stück Papier. <eos>`
- EN: With his crew stranded at sea, Christopher Columbus was able to save them from starvation by pulling 100 rabbits out of his hat.
  - Reference: `Als seine Crew strandete, konnte Christoph Columbus sie vor dem Hungertod retten, indem er 100 Kaninchen aus seinem Hut zauberte. <eos>`
  - Generated: `Mit seiner Frau verdienten, wurde auf einen Schaffen, indem sie von ihnen aus den Schlaf zu verließen, hocht, höffnet`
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
  "n_layer": 4,
  "n_head": 4,
  "n_embd": 256,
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
