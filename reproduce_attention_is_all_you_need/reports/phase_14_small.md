# Phase 14: Small model

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `89914/4995/4996`
- Initial validation loss: `10.908968`
- Best validation loss: `1.553985` at step `10000`
- Training reached the configured maximum of `10000` steps
- Best validation perplexity: `4.730`
- Best validation token accuracy: `69.11%`
- Held-out test loss: `1.522189`
- Held-out test perplexity: `4.582`
- Held-out test token accuracy: `69.44%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 6.407141 | 4.000925 | 34.59% | 3.00e-04 |
| 1000 | 3.529601 | 3.127168 | 43.96% | 2.98e-04 |
| 1500 | 2.980027 | 2.735339 | 49.45% | 2.93e-04 |
| 2000 | 2.670741 | 2.464289 | 53.69% | 2.84e-04 |
| 2500 | 2.479724 | 2.280072 | 56.67% | 2.72e-04 |
| 3000 | 2.263081 | 2.139020 | 58.80% | 2.56e-04 |
| 3500 | 2.118143 | 2.036990 | 60.53% | 2.39e-04 |
| 4000 | 2.019944 | 1.943393 | 62.08% | 2.19e-04 |
| 4500 | 1.945152 | 1.873182 | 63.26% | 1.98e-04 |
| 5000 | 1.866867 | 1.799111 | 64.52% | 1.76e-04 |
| 5500 | 1.832313 | 1.749074 | 65.22% | 1.54e-04 |
| 6000 | 1.708958 | 1.714987 | 66.05% | 1.32e-04 |
| 6500 | 1.641257 | 1.682473 | 66.62% | 1.11e-04 |
| 7000 | 1.612409 | 1.646117 | 67.26% | 9.12e-05 |
| 7500 | 1.577731 | 1.620244 | 67.71% | 7.36e-05 |
| 8000 | 1.582652 | 1.597477 | 68.13% | 5.85e-05 |
| 8500 | 1.522621 | 1.579602 | 68.50% | 4.63e-05 |
| 9000 | 1.458268 | 1.570952 | 68.76% | 3.73e-05 |
| 9500 | 1.447938 | 1.561095 | 68.96% | 3.18e-05 |
| 10000 | 1.446926 | 1.553985 | 69.11% | 3.00e-05 |

## Fixed held-out samples

- EN: I feel uneasy in my father's presence.
  - Reference: `Ich fühle mich in der Gegenwart meines Vaters unwohl. <eos>`
  - Generated: `Ich fühle meinen Vater in meinem Vater. <eos>`
- EN: Can you deliver that?
  - Reference: `Kannst du das überbringen? <eos>`
  - Generated: `Können Sie das ausgeben? <eos>`
- EN: Play Chopin for me.
  - Reference: `Spiel mir Chopin. <eos>`
  - Generated: `Spielen Sie Herrn White. <eos>`
- EN: One of the great mysteries of life is how a cat decides what to do next.
  - Reference: `Eines der größten Mysterien des Lebens ist, wie eine Katze entscheidet, was als Nächstes zu tun ist. <eos>`
  - Generated: `Eines großen Leben der Menge ist eine Katze, wie man die nächste Mann ausgeben hat. <eos>`
- EN: I had my hair cut at the barber's.
  - Reference: `Ich habe mir beim Barbier die Haare schneiden lassen. <eos>`
  - Generated: `Ich hatte meine Haare in der Haare schneiden. <eos>`
- EN: Don't accuse him of that.
  - Reference: `Wirf ihm das nicht vor. <eos>`
  - Generated: `Verwiss nicht ihn. <eos>`
- EN: He died of that disease.
  - Reference: `Er ist an dieser Krankheit gestorben. <eos>`
  - Generated: `Er starb von dieser Krankheit. <eos>`
- EN: In those days, few people could travel abroad.
  - Reference: `Damals konnten nur wenige Leute ins Ausland reisen. <eos>`
  - Generated: `In dieser Tage konnte es nach Japaner leisten. <eos>`
- EN: I canceled my hotel reservation.
  - Reference: `Ich stornierte meine Hotelreservation. <eos>`
  - Generated: `Ich habe meine Reservierung verletzt. <eos>`
- EN: She is a true witch!
  - Reference: `Sie ist wirklich eine Hexe! <eos>`
  - Generated: `Sie ist eine wahrung! <eos>`
- EN: I come from England.
  - Reference: `Ich bin aus England. <eos>`
  - Generated: `Ich komme aus England. <eos>`
- EN: The extension of the summer vacation delighted the children.
  - Reference: `Da die Sommerferien verlängert wurden, freuten sich die Kinder. <eos>`
  - Generated: `Der Ausfahmeprückte sich die Kinder über die Kinder. <eos>`
- EN: The Atlantic Ocean separates America from Europe.
  - Reference: `Der Atlantik trennt Amerika von Europa. <eos>`
  - Generated: `Der Atlantik verdient nach Europa von Europa. <eos>`
- EN: It was in 1950 that he was born.
  - Reference: `Es war 1950, als er geboren wurde. <eos>`
  - Generated: `Es war in der Krieg verließlich. <eos>`
- EN: He bought her some chocolates.
  - Reference: `Er hat ihr Pralinen gekauft. <eos>`
  - Generated: `Er hat ihr einige Gefallen gekauft. <eos>`
- EN: Does this bus go to the museum?
  - Reference: `Fährt dieser Bus zum Museum? <eos>`
  - Generated: `Hat diesen Bus zum Museum? <eos>`
- EN: This is not witchcraft.
  - Reference: `Das ist keine Hexerei. <eos>`
  - Generated: `Das ist nicht auf die Hand. <eos>`
- EN: I will never change my mind.
  - Reference: `Ich werde meine Meinung nie ändern. <eos>`
  - Generated: `Ich werde mir nie meine Meinung nie verändert. <eos>`
- EN: I didn't study either of the languages.
  - Reference: `Ich lernte keine von diesen Sprachen. <eos>`
  - Generated: `Ich habe nicht lernen, die Sprachen zu studieren.`
- EN: It says girls born under Cancer are 'daring'.
  - Reference: `Man sagt, dass Mädchen, die unter dem Zeichen Krebs geboren wurden, kühn sind. <eos>`
  - Generated: `Es sagt, dass unter der Kirschblüte sind, "Das ist "Das“. <eos>`
- EN: I would like to thank you in advance for any help that you are able to give her.
  - Reference: `Ich möchte dir im Voraus für jedwede Hilfe danken, die du ihr zu geben vermagst. <eos>`
  - Generated: `Ich würde dir gerne für dich für deine Hilfe geben, dass du ihr können können. <eos>`
- EN: You can swim, can't you?
  - Reference: `Du kannst doch schwimmen, oder? <eos>`
  - Generated: `Du kannst schwimmen, nicht wahr? <eos>`
- EN: I scribbled down his address in the back of my diary.
  - Reference: `Ich kritzelte seine Adresse auf die Rückseite meines Tagebuchs. <eos>`
  - Generated: `Ich habe seine Bücke in der Bücke meiner Tagebuch verkauft. <eos>`
- EN: I bought a new bag.
  - Reference: `Ich kaufte eine neue Tasche. <eos>`
  - Generated: `Ich habe eine neue Tasche gekauft. <eos>`
- EN: Unfortunately, the food supplies gave out before the end of winter.
  - Reference: `Leider gingen die Nahrungsmittelvorräte vor Ende des Winters zu Ende. <eos>`
  - Generated: `Leider versorgt die Verrück, bevor der Winter vor dem Winter zu verlieren. <eos>`
- EN: Why did he quit his job?
  - Reference: `Warum hat er diese Stelle aufgegeben? <eos>`
  - Generated: `Warum hat er seine Arbeit gekommen? <eos>`
- EN: It was yesterday that I met her.
  - Reference: `Ich habe sie gestern getroffen. <eos>`
  - Generated: `Es war gestern, dass ich sie gekommen habe`
- EN: I wrote down his address on a piece of paper.
  - Reference: `Ich schrieb seine Adresse auf ein Stück Papier. <eos>`
  - Generated: `Ich schrieb seine Adresse auf einem Stück Papier. <eos>`
- EN: With his crew stranded at sea, Christopher Columbus was able to save them from starvation by pulling 100 rabbits out of his hat.
  - Reference: `Als seine Crew strandete, konnte Christoph Columbus sie vor dem Hungertod retten, indem er 100 Kaninchen aus seinem Hut zauberte. <eos>`
  - Generated: `Mit seiner Kolumbus verloren, wurde sie von ihnen aus dem Rücken aus dem Rücken verließen. <eos>`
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
