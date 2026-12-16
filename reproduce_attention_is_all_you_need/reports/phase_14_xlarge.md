# Phase 14: Xlarge model

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `89914/4995/4996`
- Initial validation loss: `10.985515`
- Best validation loss: `1.198179` at step `10000`
- Training reached the configured maximum of `10000` steps
- Best validation perplexity: `3.314`
- Best validation token accuracy: `75.65%`
- Held-out test loss: `1.152003`
- Held-out test perplexity: `3.165`
- Held-out test token accuracy: `75.96%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 4.858627 | 3.337933 | 40.55% | 3.00e-04 |
| 1000 | 2.969811 | 2.615658 | 50.22% | 2.98e-04 |
| 1500 | 2.456634 | 2.269590 | 56.03% | 2.93e-04 |
| 2000 | 2.179144 | 2.047308 | 59.39% | 2.84e-04 |
| 2500 | 2.024439 | 1.895240 | 62.13% | 2.72e-04 |
| 3000 | 1.799797 | 1.788531 | 63.92% | 2.56e-04 |
| 3500 | 1.642824 | 1.702700 | 65.66% | 2.39e-04 |
| 4000 | 1.563899 | 1.623302 | 67.02% | 2.19e-04 |
| 4500 | 1.504906 | 1.546473 | 68.28% | 1.98e-04 |
| 5000 | 1.425705 | 1.482468 | 69.59% | 1.76e-04 |
| 5500 | 1.391169 | 1.423484 | 70.60% | 1.54e-04 |
| 6000 | 1.181648 | 1.390587 | 71.68% | 1.32e-04 |
| 6500 | 1.096885 | 1.346740 | 72.36% | 1.11e-04 |
| 7000 | 1.065645 | 1.307813 | 73.03% | 9.12e-05 |
| 7500 | 1.029503 | 1.271815 | 73.92% | 7.36e-05 |
| 8000 | 1.023127 | 1.241991 | 74.36% | 5.85e-05 |
| 8500 | 0.947309 | 1.224755 | 74.86% | 4.63e-05 |
| 9000 | 0.789599 | 1.215129 | 75.25% | 3.73e-05 |
| 9500 | 0.778785 | 1.207391 | 75.39% | 3.18e-05 |
| 10000 | 0.775965 | 1.198179 | 75.65% | 3.00e-05 |

## Fixed held-out samples

- EN: I feel uneasy in my father's presence.
  - Reference: `Ich fühle mich in der Gegenwart meines Vaters unwohl. <eos>`
  - Generated: `Ich fühle mich ungützlich in meinem Vater. <eos>`
- EN: Can you deliver that?
  - Reference: `Kannst du das überbringen? <eos>`
  - Generated: `Kannst du das liefern? <eos>`
- EN: Play Chopin for me.
  - Reference: `Spiel mir Chopin. <eos>`
  - Generated: `Spiel mir. <eos>`
- EN: One of the great mysteries of life is how a cat decides what to do next.
  - Reference: `Eines der größten Mysterien des Lebens ist, wie eine Katze entscheidet, was als Nächstes zu tun ist. <eos>`
  - Generated: `Einer der große Kultur ist nächlich wie eine Katze, wie man sich für das Leben machen kann. <eos>`
- EN: I had my hair cut at the barber's.
  - Reference: `Ich habe mir beim Barbier die Haare schneiden lassen. <eos>`
  - Generated: `Ich hatte mir die Haare beim Friseur gehen. <eos>`
- EN: Don't accuse him of that.
  - Reference: `Wirf ihm das nicht vor. <eos>`
  - Generated: `Vergiss ihn nicht von der Angelegenheit. <eos>`
- EN: He died of that disease.
  - Reference: `Er ist an dieser Krankheit gestorben. <eos>`
  - Generated: `Er starb an dieser Krankheit. <eos>`
- EN: In those days, few people could travel abroad.
  - Reference: `Damals konnten nur wenige Leute ins Ausland reisen. <eos>`
  - Generated: `In dieser Tagen konnten wenige Menschen ins Ausland reisen. <eos>`
- EN: I canceled my hotel reservation.
  - Reference: `Ich stornierte meine Hotelreservation. <eos>`
  - Generated: `Ich habe meine Reservierung abgesagt. <eos>`
- EN: She is a true witch!
  - Reference: `Sie ist wirklich eine Hexe! <eos>`
  - Generated: `Sie ist eine Hexe! <eos>`
- EN: I come from England.
  - Reference: `Ich bin aus England. <eos>`
  - Generated: `Ich komme aus England. <eos>`
- EN: The extension of the summer vacation delighted the children.
  - Reference: `Da die Sommerferien verlängert wurden, freuten sich die Kinder. <eos>`
  - Generated: `Die Erklärung der Sommerferien überquert die Kinder. <eos>`
- EN: The Atlantic Ocean separates America from Europe.
  - Reference: `Der Atlantik trennt Amerika von Europa. <eos>`
  - Generated: `Der Atlantische Ozean, der Amerika nach Europa kommen.`
- EN: It was in 1950 that he was born.
  - Reference: `Es war 1950, als er geboren wurde. <eos>`
  - Generated: `Es war in Washington, dass er geboren wurde. <eos>`
- EN: He bought her some chocolates.
  - Reference: `Er hat ihr Pralinen gekauft. <eos>`
  - Generated: `Er kaufte ihre Punde. <eos>`
- EN: Does this bus go to the museum?
  - Reference: `Fährt dieser Bus zum Museum? <eos>`
  - Generated: `Fährt dieser Bus zum Museum? <eos>`
- EN: This is not witchcraft.
  - Reference: `Das ist keine Hexerei. <eos>`
  - Generated: `Das ist nicht der Tat. <eos>`
- EN: I will never change my mind.
  - Reference: `Ich werde meine Meinung nie ändern. <eos>`
  - Generated: `Ich werde niemals meine Meinung ändern. <eos>`
- EN: I didn't study either of the languages.
  - Reference: `Ich lernte keine von diesen Sprachen. <eos>`
  - Generated: `Ich habe keine von beiden Sprachen studiert. <eos>`
- EN: It says girls born under Cancer are 'daring'.
  - Reference: `Man sagt, dass Mädchen, die unter dem Zeichen Krebs geboren wurden, kühn sind. <eos>`
  - Generated: `Man sagt, dass Geschädische Krebs im Kollegen von "Nut"" heißt. <eos>`
- EN: I would like to thank you in advance for any help that you are able to give her.
  - Reference: `Ich möchte dir im Voraus für jedwede Hilfe danken, die du ihr zu geben vermagst. <eos>`
  - Generated: `Ich würde dir danken, dass du darüber bei ihr für jedem danken könnt. <eos>`
- EN: You can swim, can't you?
  - Reference: `Du kannst doch schwimmen, oder? <eos>`
  - Generated: `Du kannst schwimmen, nicht wahr? <eos>`
- EN: I scribbled down his address in the back of my diary.
  - Reference: `Ich kritzelte seine Adresse auf die Rückseite meines Tagebuchs. <eos>`
  - Generated: `Ich habe seine Nachricht im Klassen meines Tagebuch aufgeschlagen. <eos>`
- EN: I bought a new bag.
  - Reference: `Ich kaufte eine neue Tasche. <eos>`
  - Generated: `Ich habe eine neue Tasche gekauft. <eos>`
- EN: Unfortunately, the food supplies gave out before the end of winter.
  - Reference: `Leider gingen die Nahrungsmittelvorräte vor Ende des Winters zu Ende. <eos>`
  - Generated: `Leider löst die Nahrungsmittel aus, bevor der Regel vor Ende. <eos>`
- EN: Why did he quit his job?
  - Reference: `Warum hat er diese Stelle aufgegeben? <eos>`
  - Generated: `Warum hat er seine Arbeit aufgegeben? <eos>`
- EN: It was yesterday that I met her.
  - Reference: `Ich habe sie gestern getroffen. <eos>`
  - Generated: `Ich habe gestern getroffen. <eos>`
- EN: I wrote down his address on a piece of paper.
  - Reference: `Ich schrieb seine Adresse auf ein Stück Papier. <eos>`
  - Generated: `Ich schrieb seine Adresse auf einer Zeitung auf Papier. <eos>`
- EN: With his crew stranded at sea, Christopher Columbus was able to save them from starvation by pulling 100 rabbits out of his hat.
  - Reference: `Als seine Crew strandete, konnte Christoph Columbus sie vor dem Hungertod retten, indem er 100 Kaninchen aus seinem Hut zauberte. <eos>`
  - Generated: `Mit seiner Mannschaft ausgezeichnet, dass sie ihnen aus dem Verhungern ausgeben wurde, um seine Hausarbeit zu verloren.`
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
  "n_layer": 12,
  "n_head": 16,
  "n_embd": 1024,
  "dropout": 0.1,
  "batch_size": 32,
  "eval_batch_size": 32,
  "learning_rate": 0.0003,
  "warmup_steps": 500,
  "min_learning_rate_ratio": 0.1,
  "weight_decay": 0.1,
  "max_steps": 10000,
  "eval_interval": 500,
  "early_stopping_patience": 4,
  "gradient_clip": 1.0,
  "sample_count": 30,
  "seed": 7
}
```
