# Phase 1 — Become One With the Data: OpenWebText (partial download, first 60k documents)

Generated 2026-09-21T09:56:37+00:00 by `src/inspect_data.py`.

## Corpus provenance

| Field | Value |
|---|---|
| Name | OpenWebText (partial download, first 60k documents) |
| Path | `data/raw/openwebtext/documents.jsonl` |
| Documents read | 60,000 |
| Raw characters | 295,394,145 |

## Length distributions

| Unit | min | p25 | median | p75 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| Characters per document | 627 | 1,817 | 3,176 | 5,549 | 32,033 | 100,000 |
| Words per document | 0 | 303 | 529 | 929 | 5,296 | 19,717 |
| Characters per line | 0 | 0 | 0 | 158 | 910 | 99,886 |

## Phase 1 checks

| Check | Finding |
|---|---|
| Encoding — mojibake | 46 (0.08%) of documents; 332 occurrences |
| Encoding — U+FFFD replacement char | 72 (0.12%) |
| Encoding — control characters | 2 (0.00%) |
| Encoding — not NFC-normalized | 16 (0.03%) |
| Markup — HTML tags/entities | 398 (0.66%) |
| Markup — Markdown links/headings | 196 (0.33%) |
| Markup — code-shaped text | 13 (0.02%) |
| Markup — contains a URL | 3,525 (5.88%); 9,011 URLs total |
| Boilerplate — nav/cookie/legal phrases | 8,095 (13.49%) |
| Duplicates — exact documents | 60,000 unique of 60,000; 0 redundant copies |
| Duplicates — repeated lines (≥20 chars, ≥2×) | 40 in top-40 |
| Language — English stopword ratio | median 0.459 (p01 0.253) |
| Language — documents below 10% stopwords | 209 (0.35%) |
| Language — non-ASCII character ratio | median 0.0031, p99 0.0192 |
| Quality — very short (<200 chars) | 0 (0.00%) |
| Quality — digit-heavy (>20% digits) | 36 (0.06%) |
| Quality — shouting (>30% uppercase) | 52 (0.09%) |
| Quality — 10+ repeated-character runs | 645 (1.07%) |
| Quality — no terminal punctuation (truncation) | 15,109 (25.18%) |

## Near-duplicate probe (word 8-grams)

Over the first 5,000 documents, fraction of each document's word 8-grams already seen in an earlier document:

- median 0.0000, p75 0.0000, p95 0.0040, p99 0.0735, max 0.2583
- 10.12% of documents share at least one 8-gram with an earlier document
- 0.00% of documents overlap an earlier document by more than half their 8-grams

This is a **measurement**, not a threshold. Phase 1.5 chooses the fuzzy deduplication cutoff from this distribution; the same normalized-8-gram machinery is reused in Phase 17 for evaluation-set contamination.

## Most repeated lines

| Count | Line |
|---:|---|
| 615 | `Story continues below advertisement` |
| 481 | `Advertisement Continue reading the main story` |
| 226 | `Article Continued Below` |
| 216 | `Newsletter Sign Up Continue reading the main story Please verify you're not a robot by clicking the box. Invalid email address. Please re-enter. You must select` |
| 209 | `Story Continued Below` |
| 206 | `Like this: Like Loading...` |
| 163 | `ADVERTISEMENT Thanks for watching! Visit Website` |
| 146 | `DC Comics April 2016 solicitations Credit: DC Comics` |
| 133 | `———————————————————————————————————————` |
| 119 | `Please enable Javascript to watch this video` |
| 112 | `Thank you for signing up. For more from The Nation, check out our latest issue` |
| 110 | `Further reading [ edit ]` |
| 106 | `Scroll down for video` |
| 104 | `Breaking News Emails Get breaking news alerts and special reports. The news and stories that matter, delivered weekday mornings.` |
| 101 | `Please enable JavaScript to view the comments powered by Disqus.` |
| 100 | `Get our daily newsletter Upgrade your inbox and get our Daily Dispatch and Editor's Picks.` |
| 88 | `Looking for news you can trust?` |
| 88 | `Subscribe to our free newsletters.` |
| 85 | `10% additional PS Plus discount` |
| 84 | `Your browser does not support HTML5 video tag.Click here to view original GIF` |
| 84 | `Copyright © 2019 The Washington Times, LLC. Click here for reprint permission.` |
| 80 | `Video Loading Video Unavailable Click to play Tap to play The video will start in 8 Cancel Play now` |
| 77 | `This fluorescent yellow illuminated retroreflective bollard should have made itself more visible.` |
| 73 | `Have a tip we should know? tips@mediaite.com` |
| 72 | `*Introductory pricing schedule for 12 month: $0.99/month plus tax for first 3 months, $5.99/month for months 4 - 6, $10.99/month for months 7 - 9, $13.99/month ` |

## Observed failure modes (examples)

### mojibake (46 documents)

- doc #5358: `George W. Bush has shoved American politics into the dark realm of the lunatic right, zipping past Joe McCarthy into territory previously covered by historical accounts of Germany in the 1940s. We've lost our right to see an attorney, to confront our accusers, even to get a fair trial. Government ag`
- doc #5414: `PRFC will host group D at Juan RamÃ³n Loubriel Stadium starting March 14 ⏎  ⏎ San Juan, Puerto Rico- Puerto Rico FC is excited and proud to announce that it will take part in the 2017 Caribbean Club Championship, and will host Group D. After many days of diligence and hard work by PRFC President Tom`
- doc #6657: `Mayor of the 8th borough of Paris warned that France's proposed marriage equality bill would lead to taboos like incest and paedophilia being legalised. His words were sharply criticized ⏎  ⏎ The mayor of Paris’s 8th borough (arrondissement), FranÃ§ois Lebel, stated, in his official municipal public`

### replacement_char (72 documents)

- doc #1489: `The state of Rond�nia in western Brazil is one of the most deforested parts of the Amazon. In the past three decades, clearing and degradation of the state�s original 51.4 million acres, an area slightly smaller than the state of Kansas has been deforested: ⏎  ⏎  ⏎  ⏎ 4,200 square kilometers cleared`
- doc #1965: `In the spirit of Valentine’s Day, Donald Trump handed Justin Trudeau the rose he coveted on Monday in Washington. Like all roses, it comes with thorns. Only time will tell whether those thorns matter more than the flower itself. Until then, the first face-to-face meeting between the prime minister a`
- doc #1999: `'Baahubali ��� the beginning' produced by Shobhu Yarlagadda and directed by S S Rajamouli won the honours at the awards which were announced on Monday. The Telugu film industry is the most prolific film industry in the world itself. If India produces the world���s most number of films, it is Telugu `

### control_chars (2 documents)

- doc #7268: `When IGN pressed for a status update on the rumoured Half-Life and Portal movies, JJ Abrams responded, "Not yet, but they're in development, and we've got writers, and we're working on both those stories. But nothing that would be an exciting update." Au contraire, Mr Abrams; confirmation of their e`
- doc #21480: `COLOGNE, Germany: A peaceful protest turned violent in the blink of an eye today as German police turned water canon on the Patriotic Europeans Against the Islamisation of Europe (PEGIDA) march against the rape of German girls by refugees. ⏎  ⏎ The protest had been called at short notice in response`

### html (398 documents)

- doc #159: `Over the years, I've learned to be cautious with C++ pointers. In particular, I'm always very careful about who owns a given pointer, and who's in charge of calling delete on it. But my caution often forces me to write deliberately inefficient functions. For example: ⏎  ⏎ vector < string > tokenize_`
- doc #193: `NOTE: this website was build using Miraj. The source code is available at: miraj-project/homepage . Many other simple examples with commented code are available at miraj-project/demos/hello-world ⏎  ⏎ Components can also be easily defined as one-off elements for use in a single page. Both page and c`
- doc #282: `rplotengine: R as a Plotting Engine ⏎  ⏎ Generate basic charts either by custom applications, or from a small script launched from the system console, or within the R console. Two ASCII text files are necessary: (1) The graph parameters file, which name is passed to the function 'rplotengine()'. The`

### markdown (196 documents)

- doc #159: `Over the years, I've learned to be cautious with C++ pointers. In particular, I'm always very careful about who owns a given pointer, and who's in charge of calling delete on it. But my caution often forces me to write deliberately inefficient functions. For example: ⏎  ⏎ vector < string > tokenize_`
- doc #858: `Media Statement For Immediate Release: Thursday, March 31, 2016 ⏎  ⏎ Contact: Media Relations, ⏎  ⏎ (404) 639-3286 ⏎  ⏎ CDC is investigating how one of its laboratory workers who was recently diagnosed with Salmonella infection may have acquired their infection due to work they performed in a BSL-2 `
- doc #1050: `This article is going to be somewhat different in that I’m not really writing it for the typical embedded systems engineer. Rather it’s kind of a specialized topic, so don’t be surprised if you get bored and move on to something else. That’s fine by me. ⏎  ⏎ Anyway, let’s just jump ahead to the punc`

### code (13 documents)

- doc #1075: ` ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎ window._taboola = window._taboola || []; _taboola.push({ mode: 'thumbnails-c', container: 'taboola-interstitial-gallery-thumbnails-5', placement: 'Interstitial Gallery Thumbnails 5', target_type: 'mix' }); ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎ window._taboola = window._taboola || []; _taboo`
- doc #1141: ` ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎ window._taboola = window._taboola || []; _taboola.push({ mode: 'thumbnails-c', container: 'taboola-interstitial-gallery-thumbnails-5', placement: 'Interstitial Gallery Thumbnails 5', target_type: 'mix' }); ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎ window._taboola = window._taboola || []; `
- doc #1872: `Developers can use flags for many different things, but today the use-case we're going to discuss is all about protecting your data. Imagine a very real scenario in which you want to be able to protect a variable in certain situations. In this quick tutorial, we'll talk about a use-case in JavaScrip`

### boilerplate (8,095 documents)

- doc #6: `× Some Seattle businesses closed for ‘A Day Without Immigrants’, but others decided against it ⏎  ⏎ SEATTLE — While there is no official list of local businesses participating in this movement, “A Day Without Immigrants”, we did find some businesses that had closed their doors and posted signs up sa`
- doc #10: `Story highlights Tyka Nelson says her brother's favorite color was ... orange ⏎  ⏎ The late musical artist's brand has been all about the color purple ⏎  ⏎ (CNN) Tyka Nelson just tweaked a major part of Prince's legacy. ⏎  ⏎ The sister of the late superstar talked to the Evening Standard about an up`
- doc #15: `Ready to fight back? Sign up for Take Action Now and get three actions in your inbox every week. You will receive occasional promotional offers for programs that support The Nation’s journalism. You can read our Privacy Policy here. Sign up for Take Action Now and get three actions in your inbox eve`

### digit_heavy (36 documents)

- doc #67: `No. 1 - Retired for Billy Martin Earle Combs 1929-1935 George Selkirk 1934 Roy Johnson 1936 Frank Crosetti 1937-1944 Tuck Stainback 1944 George Stirnweiss 1945-1950 BILLY MARTIN 1951-1957 Bobby Richardson 1958-1966 Bobby Murcer 1969-1974 No. 2 Mark Koenig 1929-1930 Yats Yuestling 1930 Joe Sewell 193`
- doc #2805: `Blog Archive Mar 2018 (2) Feb 2018 (5) Jan 2018 (9) Dec 2017 (1) Apr 2017 (4) Mar 2016 (3) Jan 2016 (2) Sep 2015 (1) Jul 2015 (3) Jun 2015 (4) Apr 2015 (2) Mar 2015 (4) Feb 2015 (3) Jan 2015 (4) Nov 2014 (7) Oct 2014 (4) Sep 2014 (1) Aug 2014 (1) Jul 2014 (2) Jun 2014 (5) May 2014 (7) Apr 2014 (5) M`
- doc #5016: `Now that every team in the United Soccer League has played at least one home game (and I have all the data points), here’s our first complete look at the attendance figures for the Division III league through the games of May 31: ⏎  ⏎  ⏎  ⏎ Team G Total Average Median High Low Sacramento Republic FC`

### shouting (52 documents)

- doc #853: `When Ellen DeGeneres recently had Christina Aguilera on as a guest, she decided to ask the singer about one of the most disturbing pictures of her that has ever been taken. ⏎  ⏎ This one: ⏎  ⏎ “There’s a picture of you — was it you staring at Hillary or you staring at Hillary?” DeGeneres asked… ⏎  ⏎`
- doc #1886: `Vote for HB-6923 Roll Call Number 412 The Speaker ordered the vote be taken by roll call at 2:21 p.m. The following is the result of the vote: Total Number Voting....................... 142 Necessary for Passage..................... 72 Those voting Yea......................... 142 Those voting Nay..`
- doc #2328: `WHEN: Today, Monday, May 18th ⏎  ⏎ WHERE: CNBC's "Squawk Box" ⏎  ⏎ Following is the unofficial transcript of a CNBC interview with AT&T Chairman & CEO Randall Stephenson on CNBC's "Squawk Box" (M-F, 6AM-9AM ET) today. Following is a link to the interview on CNBC.com: http://video.cnbc.com/gallery/?v`

### repeat_run (645 documents)

- doc #85: `This is why friends shouldn’t let friends drive drunk. ⏎  ⏎ New Jersey cops scored a drunk-driving hat trick when they busted a motorist for DUI, then pinched her two sloshed friends who separately drove to the police station to pick her up. ⏎  ⏎ It all started when a cop in Readington Township pull`
- doc #151: `LeBron James has been ridiculed after people pointed out that his rant targeting “uneducated” Trump voters was itself full of linguistic errors that suggest James isn’t the sharpest knife in the drawer. ⏎  ⏎ “And am I saying that the people of Ohio wasn’t educated?” the NBA star pondered. “Am I sayi`
- doc #325: `RE: Host for POTUS in Miami ⏎  ⏎ From:ReedA@dnc.org To: SnowdenK@dnc.org, Bobby_Schmuck@who.eop.gov, MARSHALL@dnc.org, ReynoldsL@dnc.org, DaceyA@dnc.org CC: RivardC@dnc.org, MarquezK@dnc.org, KaplanJ@dnc.org, CoxC@dnc.org Date: 2016-05-12 13:59 Subject: RE: Host for POTUS in Miami ⏎  ⏎ I lean no to `

### truncated (15,109 documents)

- doc #9: ` ⏎  ⏎ We’ve always pictured Scandinavia as the home of grisly crime fiction, weird pop music and IKEA. But it looks like there’s a growing custom scene too. ⏎  ⏎ Shops like the Wrenchmonkees and Unique Custom Cycles need no introduction. But straight after last week’s Norwegian Yamaha GTS comes this`
- doc #10: `Story highlights Tyka Nelson says her brother's favorite color was ... orange ⏎  ⏎ The late musical artist's brand has been all about the color purple ⏎  ⏎ (CNN) Tyka Nelson just tweaked a major part of Prince's legacy. ⏎  ⏎ The sister of the late superstar talked to the Evening Standard about an up`
- doc #14: `Get cool in-game extras with amiibo accessories! Just tap to score new characters, game modes, or other perks. ⏎  ⏎ One amiibo may work with multiple games. You might get new outfits, power-ups, or other fun bonuses. ⏎  ⏎  ⏎  ⏎ Link is the main character in The Legend of Zelda games. A young boy liv`

### low_stopword (209 documents)

- doc #112: `At the sacred convocation of Concordia Lutheran Seminary, Edmonton (25 May), and the Call Service of Concordia Lutheran Theological Seminary, St. Catharines (27 May), the following placements were announced. More news and photos will follow later. ⏎  ⏎ Pastoral Candidate Placements ⏎  ⏎ Andrew Cottr`
- doc #139: `Caution: JavaScript execution is disabled in your browser or for this website. You may not be able to answer all questions in this survey. Please, verify your browser parameters. ⏎  ⏎ govTogether Feedback Language: עברית - Hebrew Беларускі - Belarusian Кыргызча - Kyrgyz Македонски - Macedonian Монго`
- doc #288: `CC Saad Akhtar (CC BY 2.0)​ ⏎  ⏎ Vandaag brengen we op onze website een dossier over detachering – het tijdelijk tewerkstellen van EU-burgers uit een lidstaat in een andere lidstaat, waarbij ze hun sociale zekerheid in hun land van herkomst kunnen blijven regelen. ⏎  ⏎ Een aantal zaken valt op. ⏎  ⏎`

## Manual inspection

Automated counts locate suspicion; they do not replace reading. See the companion dump next to this report and record, by hand, whether the sampled documents read as whole documents or as scraped fragments.

