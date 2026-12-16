# Phase 13: Early stopping and learning-rate decay

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `9000/500/500`
- Initial validation loss: `10.908735`
- Best validation loss: `1.605636` at step `3500`
- Training stopped at step `5500` after `4` non-improving evaluations
- Best validation perplexity: `4.981`
- Best validation token accuracy: `69.78%`
- Held-out test loss: `1.712175`
- Held-out test perplexity: `5.541`
- Held-out test token accuracy: `68.98%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 5.892564 | 3.054775 | 47.28% | 3.00e-04 |
| 1000 | 2.569550 | 2.201560 | 58.82% | 2.98e-04 |
| 1500 | 1.950277 | 1.866260 | 64.54% | 2.93e-04 |
| 2000 | 1.587221 | 1.720586 | 66.85% | 2.84e-04 |
| 2500 | 1.325748 | 1.634651 | 68.83% | 2.72e-04 |
| 3000 | 1.119244 | 1.617694 | 69.49% | 2.56e-04 |
| 3500 | 0.967153 | 1.605636 | 69.78% | 2.39e-04 |
| 4000 | 0.842099 | 1.616782 | 70.36% | 2.19e-04 |
| 4500 | 0.735011 | 1.614353 | 70.80% | 1.98e-04 |
| 5000 | 0.630368 | 1.624430 | 70.75% | 1.76e-04 |
| 5500 | 0.553995 | 1.668051 | 70.87% | 1.54e-04 |

## Fixed held-out samples

- EN: A woman wearing a veil is sitting in front of a blanket.
  - Reference: `Eine Frau mit einem Schleier sitzt vor einer Decke. <eos>`
  - Generated: `Eine Frau mit einer Decke sitzt vor einer Decke. <eos>`
- EN: A male in a black shirt, and black pants, working on the engine of an old, green antique automobile, with a yellow gas canister sitting on the grass.
  - Reference: `Ein Mann in einem schwarzen Hemd und schwarzen Hosen, der auf dem Motor eines alten, grünen, antiken Autos arbeitet, während ein gelber Benzinkanister im Gras steht. <eos>`
  - Generated: `Eine männliche Person in schwarzer Hosen, die auf dem grünen Wiesen in einem schwarzen Umzimmer, der Nähe eine Reihe von Gemünenbrille sitztung sitzt. <eos>`
- EN: An older man with a "slow" sign smiles at the camera.
  - Reference: `Ein älterer Mann mit einem „slow“-Schild lächelt in die Kamera. <eos>`
  - Generated: `Ein älterer Mann mit einem „Obama“-Kamera lächelt die Kamera. <eos>`
- EN: A smiling young woman in an orange jacket and jeans, walking down a hiking trail.
  - Reference: `Eine lächelnde junge Frau in orangefarbener Jacke und Jeans geht einen Wanderweg entlang. <eos>`
  - Generated: `Eine lächelnde Frau in orangefarbenem Jeans und Jeans geht einen Pfad entlang. <eos>`
- EN: A group of people walking down a trail in the woods.
  - Reference: `Eine Gruppe geht einen Pfad im Wald hinunter. <eos>`
  - Generated: `Eine Gruppe geht in einem Wald einen Weg entlang. <eos>`
- EN: Two young girls, one blond and the other brunette, jump on a green couch in a bright, sun drenched room.
  - Reference: `Zwei kleine Mädchen, eins blond und eins brünett, springen auf einer grünen Couch in einem hellen, sonnendurchfluteten Zimmer. <eos>`
  - Generated: `Zwei kleine Mädchen, einer grünen Hünen kleinen Jungen, während einen grünen Couch auf einem hellbraunen Stadtzeiten, während`
- EN: An old man with a mustache is sitting down holding a gun and smiling.
  - Reference: `Ein sitzender alter Mann mit Schnauzbart hält ein Gewehr und lächelt. <eos>`
  - Generated: `Ein alter Mann mit Schnurrbart sitzt mit Schnurrze und lächelt eine Schusswerkze. <eos>`
- EN: A young man playing an electric guitar while sitting on the sidewalk.
  - Reference: `Ein junger Mann sitzt auf dem Gehsteig und spielt E-Gitarre. <eos>`
  - Generated: `Ein junger Mann spielt auf einer Gitarre und spielt auf dem Bürgersteig. <eos>`
- EN: A man wearing glasses and a blue jacket is smiling while men behind him are cooking on a grill.
  - Reference: `Ein Mann mit Brille und blauer Jacke lächelt, während Männer hinter ihm auf einem Grill kochen. <eos>`
  - Generated: `Ein Mann mit Brille und einer blauen Jacke lächelt, während hinter ihm koch. <eos>`
- EN: A little girl sits in a highchair, looking unhappy.
  - Reference: `Ein kleines Mädchen sitzt in einem Hochstuhl und schaut unglücklich drein. <eos>`
  - Generated: `Ein kleines Mädchen sitzt in einem Hochststück hoch in ein Blatt. <eos>`
- EN: There is a construction site with a backhoe and a man with a shovel.
  - Reference: `Eine Baustelle mit einem Bagger und einem Mann mit einer Schaufel ist zu sehen. <eos>`
  - Generated: `Eine Baustelle mit einem Hosen und ein Mann auf einem Mann mit einem Mann einer Schaufel eine Straße`
- EN: An Asian man lies on a tiled floor with two children, using old clothes for pillows.
  - Reference: `Ein asiatischer Mann liegt mit zwei Kindern auf einem Fliesenboden und verwendet alte Kleidung als Kissen. <eos>`
  - Generated: `Ein asiatischer Mann liegt auf einem gegenenenenenenenenen Holz und zwei als kleinen Jungen. <eos>`
- EN: A woman with short blond-hair rises from a chair as another woman in a burgundy shirt laughs.
  - Reference: `Eine Frau mit kurzen blonden Haaren steht von einem Stuhl auf, während eine andere Frau in einem burgunderroten Oberteil lacht. <eos>`
  - Generated: `Eine Frau mit kurzem Haar in einem Bikini-Kahn hinter einem anderen Frau mit einem anderen Frau in einem Bikini-Shirt. <eos>`
- EN: A group of people are eating in a restaurant with a mural of a lady shopping behind them.
  - Reference: `Eine Gruppe von Menschen isst in einem Restaurant, hinter ihnen ist ein Wandbild von einer Dame beim Einkaufen. <eos>`
  - Generated: `Eine Gruppe von Menschen isst in einem Mauer mit einem Geschäft eines Einkaufswagen. <eos>`
- EN: A person on a motorcycle popping a wheelie in a parkinglot.
  - Reference: `Ein Mensch auf einem Motorrad fährt auf einem Parkplatz nur auf dem Hinterrad. <eos>`
  - Generated: `Eine Person auf einem Motorrad, die in einem Parkplatz einen Parkplatz schwimmt. <eos>`
- EN: A child is jumping into the water next to a pile of seaweed.
  - Reference: `Ein Kind springt neben einem Haufen Seetang ins Wasser. <eos>`
  - Generated: `Ein Kind springt im Wasser neben einem Haufen. <eos>`
- EN: People skate in an urban outdoor ice skating rink
  - Reference: `Menschen fahren Schlittschuh auf einer Outdoor-Eislaufbahn in einer Stadt. <eos>`
  - Generated: `Menschen in einer städtischen Einkaufhre in einer städtischen Eis. <eos>`
- EN: A man demonstrating how a computer system works.
  - Reference: `Ein Mann zeigt, wie ein Computersystem funktioniert. <eos>`
  - Generated: `Ein Mann schößt ein Computerbildet. <eos>`
- EN: Two old men with hats are standing in between cars with their accordions.
  - Reference: `Zwei alte Männer mit Hüten stehen mit Akkordeons zwischen Autos. <eos>`
  - Generated: `Zwei alte Männer mit Hüten stehen zwischen zwischen Zuschauern. <eos>`
- EN: A brindle-coated dog is growling at a jumping brown dog with purple collar inside a park enclosure.
  - Reference: `In einem Park knurrt ein gestromerter Hund einen springenden braunen Hund mit violettem Halsband an. <eos>`
  - Generated: `Ein versucht einen brauner Hund, der eine brauner Hund mit einem braunen Hund in violetten Halsband schaut. <eos>`
- EN: Two men fighting while playing frisbee.
  - Reference: `Zwei Männer, die Frisbee spielen und miteinander kämpfen. <eos>`
  - Generated: `Zwei Männer kämpfen spielen, währenderes braune. <eos>`
- EN: A man in a black outfit poses in front of the eiffel tower.
  - Reference: `Ein Mann mit schwarzem Outfit posiert vor dem Eiffelturm. <eos>`
  - Generated: `Ein Mann in schwarzem Outfit posiert vor der Vorderse. <eos>`
- EN: Two men beating on drums and one man blowing a horn sitting outside.
  - Reference: `Zwei Männer schlagen Trommeln und ein Mann bläst ein Horn; sie sitzen im Freien. <eos>`
  - Generated: `Zwei Männern und ein Mann, einer sitzen mit einem Mann aufblätzen. <eos>`
- EN: A little girl is sitting in the grass balancing a rock on her arm.
  - Reference: `Ein kleines Mädchen sitzt im Gras und balanciert einen Stein auf dem Arm. <eos>`
  - Generated: `Ein kleines Mädchen sitzt auf dem Gras und hat einen Felsen und hat einen Arm. <eos>`
- EN: A girl with a pink striped shirt is walking up a set of stone stairs.
  - Reference: `Ein Mädchen mit einem rosafarbenen gestreiften Hemd geht eine Steintreppe hinauf. <eos>`
  - Generated: `Ein Mädchen mit einem gestreiften Hemd geht eine Treppe hinunter. <eos>`
- EN: A female is working in a laboratory with science equipment.
  - Reference: `Eine weibliche Person arbeitet in einem Labor mit Forschungsausrüstung. <eos>`
  - Generated: `Eine weibliche Person arbeitet mit nach einem Skateboardfahrzeit führt. <eos>`
- EN: A blond lady in a pink shirt is singing in front of a brick wall.
  - Reference: `Eine blonde Dame in pinkfarbenem Hemd singt vor einer Ziegelmauer. <eos>`
  - Generated: `Eine blonde Dame in pinkfarbenem Hemd singt vor einer Ziegelmauer. <eos>`
- EN: Child in orange jacket and a helmet playing in the snow.
  - Reference: `Ein Kind mit einer orangefarbenen Jacke und einem Helm spielt im Schnee. <eos>`
  - Generated: `Kind in orangefarbener Jacke und Helm spielt im Schnee. <eos>`
- EN: Urban Tree worker pruning a tree while suspended by a harness.
  - Reference: `Städtische Baumarbeiter sind in Geschirren aufgehängt und stutzen einen Baum. <eos>`
  - Generated: `Ein Arbeiter, der etwas bei einem Baum einen Verkuchen trägt, während ein Einkaufswagen`
- EN: A man dressed as a cook enjoys a meal and bottle of wine in an empty restaurant.
  - Reference: `Ein als Koch gekleideter Mann in einem leeren Restaurant genießt eine Mahlzeit und eine Flasche Wein. <eos>`
  - Generated: `Ein Mann trägt eine Küche und unter eine leeren Flasche eine leeren Flasche in einem leeren Stückt. <eos>`

## Configuration

```json
{
  "num_examples": 10000,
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
