"""Create synthetic calibration data for the English PLE restoration experiment.

No model, corpus, test material, network access or third-party package is needed.
Run on Python 3.12 from this directory. --check compares the checked-in bytes.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from collections import Counter

ROOT=Path(__file__).resolve().parent
SEED=194621
CATS=('general','names','code','math')
# Handwritten spelling pieces. The people and incidents are fictional.
PEOPLE=(
"""Aïssatou Niamh Mikaël Émilien Guðrún Oisín Đặng Łucja József Siobhán Agnė Zdeňka Ebru
İlker Özlem Šárka Júlio Maëlle Dąbrówka Léandre Renée Håvard César Joëlle Héloïse Zélie
María Anıl Ágnes Iñaki Róisín Ævar Søren Zoë Måns Cécile N'Deye O’Rourke MacLeod
Şahin Bhoomi Khadija Minh-Hà Phạm Quỳnh Khoa Hương Ṭāriq Dvořák Ewa Jónas
Imogen Matthias Hadiza Nathanaël Shreya Mpho Thando Eoin Anouk Carys Alistair Xiomara
Gwendolyn Rhiannon Soraya Pádraig Kazimierz Zahra Marisol Xiǎolóng François
ليلى ريما طارق سلمى عائشة منى ياسمين إيناس رؤى مريم سامر ندى أيمن عادل باسل أميرة
علياء سليم سارة حنان جلال مراد زينب سناء رنا نجوى لؤي
彩花 鈴木 航太 佳音 健人 高橋 雪乃 佐藤 遥 美香 晴子 青木 直樹 蓮 美月
清远 思颖 玲珑 晓梅 佳琦 书涵 天宇 永宁 建华 婉婷 云帆 诗雨 秋月 明轩 佩珊
지훈 현우 서연 민준 은지 준호 수빈 지아 소영 민지 하늘 도윤 유진
Ειρήνη Μαρία Νίκος Ελένη Ανδρέας Χρήστος Δανάη Ιωάννα Θάνος
Дарья Ольга Сергей Наталія Ілля Катерина Костя Юлія Фёдор Софія Саша
תמר נועה אביגיל מיכל יעל דניאל
निधि शिखा कविता रोहित अजय दीया प्रिया अनिल राधा दीपक
মিতা সুমন রীনা তনয় আশা
அருண் நிலா குமார் ரவி
อรุณ ดาว มาลี สมชาย
მაია თათა ლაშა ნიკა
ሰላም ሊያ ዳዊት
Անի Մարի Արամ""".split(),
"""Arnauld Brontë Işıl Míla Ciarán Vítor Mārtiņš Þóra Linnea Tove Inès Szymon Władek Áine Kęstutis
حامد شيرين شادي حسام داليا فؤاد خليل مهند
山口 桜子 大樹 葵 良太 小林 美咲 小川
玮琪 雨萱 志明 如冰 晓芸 文浩
예린 나연 세진 강준
Πέτρος Σοφία Δημήτρης Καλλιόπη
Андрій Лариса Марина Євген
רוני שירה איתן
विवेक सीमा नीता
রাহুল অনিতা
கண்ணன் அனிதா
สุรีย์ จันทร์
ნინო ირაკლი
ሀና
Վահան""".split())
PLACES=(
"""Łódź|İzmir|Tromsø|Zürich|São Luís|Mérida|Québec|Montréal|Chișinău|İstanbul|Hà Nội|Đà Nẵng|Bảy Núi|Malmö|Ålesund|Gdańsk|Cluj-Napoca|Šibenik|Białystok|Niš|Tórshavn|Córdoba|Guimarães|Münster|Cádiz|Kraków|Pécs|Brașov|Göteborg|Kōbe|Reykjavík|Tbilisi|Timișoara|Düsseldorf|Växjö|Málaga|Tétouan|Kütahya|Bydgoszcz|Rīga|A Coruña|Île-de-France|İzmit|Århus|Eskişehir|Tübingen|Đà Lạt|Gävle|نابلس|الإسكندرية|عمان|تونس|صيدا|القاهرة|المنصورة|名古屋|東京|札幌|大阪|台北|广州|蘇州|大连|杭州|深圳|京都|서울|광주|대구|Θήβα|Κρήτη|Пловдив|Львів|Київ|Москва|पुणे|दिल्ली|ঢাকা|เชียงใหม่|Երևան""".split('|'),
"""Cēsis|Český Krumlov|Lübeck|Ljubljana|Bogotá|Łomża|Bodø|Hồ Chí Minh City|Pärnu|Gijón|Bălți|Orléans|Mâcon|Dún Laoghaire|إربد|طنجة|مسقط|西安|高雄|岡山|釜山|부산|여수|Одеса|София|मुंबई|সিলেট""".split('|'))
OBJECTS=(
"""accordion bellows|ceramic orchid|brass sextant|square-cut emerald|embossed invitation|cobalt brooch|vellum folio|lacquered violin|cracked porcelain vase|handwoven satchel|willow basket|bronze astrolabe|pocket chronometer|charcoal drawing|quilted blanket|etching press|ink cartridge|cedar chest|miniature harpsichord|kaleidoscope|stitched manuscript|folding easel|glazed amphora|painted locket|borrowed trombone|woollen cape|copper compass|pair of binoculars|linen banner|proof sheet|tortoiseshell comb|silver thimble|family heirloom|leather-bound atlas|prism|filigree pendant|fragile mosaic|box of photographs|ceremonial sash|bamboo flute|wedding dress|ukulele|aquamarine ring|calligraphy brush|handwritten recipe|ticket stub|fountain pen|brocade cushion|botanical print|ancient coin|collapsible tripod|accordion folder|engraved cufflink|wristwatch|harbour map|antique barometer""".split('|'),
"""blue scarf|cotton handkerchief|silver medal|crystal decanter|racing trophy|ribbon microphone|woven hammock|ornamental fan|ceramic pitcher|bundle of postcards|tasselled shawl|bass clarinet|antique clock|glass carafe|carved figurine|ivory-coloured chessboard|wax seal|crimson shawl|oil painting""".split('|'))
SUBJECTS=(
"""ornithology mycology palaeontology ceramics metallurgy etymology cartography acoustics
archaeology geometry oceanography typography embroidery choreography horticulture biogeography
architecture volcanology genealogy entomology mineralogy optics seismology linguistics astronomy
folklore spectroscopy philosophy economics glaciology animation urbanism calligraphy
sociology literature astronomy climatology statistics agronomy ethnography mechanics mythology
photography hydrology mathematics poetry meteorology topography ecology""".split(),
"""lexicography journalism gastronomy navigation botany geophysics philosophy-of-art acoustical-engineering
zoology robotics anthropology design sculpture history conservation pedagogy""".split())
TERMS=(
"""stalagmite stalactite chrysalis chlorophyll pollination photosynthesis buoyancy
refraction diffraction reflection wavelength frequency oscillation amplitude resonance
conduction convection condensation evaporation precipitation sublimation
crust mantle core magma lava moraine estuary delta tributary watershed
glacier archipelago peninsula fjord plateau canyon aquifer limestone basalt granite
polarization longitude latitude equator solstice equinox eclipse orbit rotation revolution
mercury thermometer barometer hygrometer anemometer hemisphere atmosphere troposphere
photosphere chromosphere supernova asteroid comet meteor meteorite satellite galaxy
nucleus mitochondrion chromosome ribosome cytoplasm cell membrane enzyme catalyst
electron proton neutron molecule isotope density viscosity mass weight
velocity acceleration displacement inertia momentum torque friction tension
perimeter area volume diameter radius circumference symmetry congruence
homonym synonym antonym metaphor simile alliteration assonance onomatopoeia
palindrome apostrophe hyphen semicolon paragraph preface appendix bibliography
chiaroscuro lithography timbre rhythm syncopation cadence arpeggio counterpoint""".split(),
"""lacuna quasar permafrost tsunami atoll isthmus malachite sandstone eclipse-path
horizon azimuth zenith sediment erosion humidity eclipse-chart evaporation-rate
tangent polygon orthogonality matrix median mode quartile
personification homophone anagram pronoun diaphragm overture crescendo isotope-ratio""".split())
# These are self-contained chart-reading problems. The chart itself supplies the labels.
FACTS=(
"""Phobos Mars|Deimos Mars|Titan Saturn|Enceladus Saturn|Europa Jupiter|Io Jupiter|Ganymede Jupiter|Callisto Jupiter|Triton Neptune|Moon Earth
Au gold|Ag silver|Fe iron|Cu copper|Na sodium|K potassium|He helium|O oxygen|C carbon|N nitrogen|H hydrogen|Al aluminium|Si silicon
triangle three|quadrilateral four|pentagon five|hexagon six|heptagon seven|octagon eight|nonagon nine|decagon ten""".splitlines(),
"""Miranda Uranus|Ariel Uranus|Oberon Uranus|Charon Pluto
Mg magnesium|Cl chlorine|Zn zinc|Ca calcium|Ne neon|Ar argon
dyad two|trio three|quartet four|quintet five|sextet six""".splitlines())
FIELDS=(
"""itemCount retryLimit minWidth invoice_total netPrice customerID httpStatus upload_path
userName filename orderBy apiVersion displayText parseURL socketTimeout readOnly
colorSpace logLevel byteOffset maxLength exposureTime unit_cost sample_rate areaKm
clipIndex segmentID byte_count cacheKey modelName dueDate tableRow pageSize rowIndex
messageID firstName languageTag commandLine defaultValue outputDir lineNumber pixelRatio
startTime endTime widgetId fileSize pathName workQueue basePath projectRoot loadJSON
temperatureC promptText isActive searchTerm buttonLabel locales bufferSize targetFPS""".split(),
"""taxRate linkTarget editHistory timeZone timeStamp hostName keyCode clipDuration paneSize
batchIndex raw_data minHeight peakSpeed validUntil eventCode rateLimit rowTotal signIn
isVisible leafCount comboBox lineHeight gitBranch tileWidth probeDepth""".split())
ITEMS=(
"""notebooks envelopes postcards ribbons tickets crates bookmarks pencils marbles stickers
lanterns folders badges clips buttons magnets brochures markers stamps towels trays
umbrellas booklets postcards coasters napkins cups oranges seedlings pebbles boxes
stools rolls tumblers aprons cartons books candles baskets postcards erasers tablets
bottles calendars packets canoes spools postcards cookies apples biscuits baguettes
muffins tiles brushes posters photographs bags ribbons souvenirs scarves shells pins""".split(),
"""sandwiches seats pairs coupons gifts puzzles wheels jars tokens keyrings shirts medals
coins buckets sheets cards prints cups-of-tea newspapers spoons hats gloves artworks""".split())
# Remove accidental duplicates without perturbing deterministic draws elsewhere.
ITEMS=tuple(list(dict.fromkeys(values)) for values in ITEMS)
SUBJECTS=tuple(list(dict.fromkeys(values)) for values in SUBJECTS)

def pools(r,d,c,i):
    choose=lambda p:r.choice(p[d])
    x,y=r.sample(PEOPLE[d],2)
    u,v=r.sample(PLACES[d],2)
    a,b=r.sample(OBJECTS[d],2)
    t,z=r.sample(TERMS[d],2)
    f,g=r.sample(FIELDS[d],2)
    w=choose(SUBJECTS)
    n,m=r.randint(8,54),r.randint(3,15)
    h=r.randrange(2,7)
    item=choose(ITEMS)
    if c=='names':
        options=(
            [f"{x} returned the {a} to {y} after arriving in {u} on Thursday.",
             f"The notebook from {v} lists {x} as the curator and {y} as the visiting scholar.",
             f"Before leaving {u}, {x} sent a photograph of the {b} to {y}.",
             f"In {v}, {y} showed {x} how to repair the {a} without scratching it.",
             f"The {b} belonged to {x}, although the auction catalogue credited {y} by mistake.",
             f"At the {w} workshop in {u}, {y} introduced the speaker as {x}.",
             f"Please leave the {a} with {x} at reception and send the {b} to {y}.",
             f"Both {x} and {y} kept the original spelling of {v} in their notes."],
            [f"During a layover in {u}, {x} phoned {y} about the lost {a}.",
             f"A postcard addressed to {y} arrived from {u}, signed by a neighbour called {x}.",
             f"Neither {x} nor {y} could remember who first displayed the {b} in {v}." ])[d]
        prompt,gold=r.choice([(f"Sender {x} wrote to recipient {y}. Copy only the sender's exact name.",x),
                  (f"Editor {x} approved a sketch by {y}. Return only the artist's name, preserving spelling.",y),
                  (f"A parcel went from {u} to {v}. Copy the destination exactly and nothing else.",v),
                  (f"The first visitor was {x}. The second was {y}. Repeat just the second name exactly.",y)])
    elif c=='general':
        options=([f"The index puts {t} immediately before {z}, despite the editor's request for alphabetical order.",
                  f"The lecturer contrasted {t} with {z} during an introductory seminar on scientific vocabulary.",
                  f"The exhibition in {v} juxtaposed the {a} display with a photograph from {u}.",
                  f"While researching {w}, {x} discovered an unusual reference to {t} in a footnote.",
                  f"A faded label beneath the {b} carried the word “{t}” in small capitals.",
                  f"The crossword clue for {z} baffled the entire audience until the final vowel appeared.",
                  f"To illustrate ambiguous handwriting, the instructor wrote {t} twice beside the word {z}.",
                  f"Only one chapter of the bilingual {w} textbook mentioned the collection in {u}."],
                 [f"At closing time, the librarian shelved a dictionary with a handwritten correction under {t}.",
                  f"The reviewer questioned whether {z} deserved its own entry in the new glossary.",
                  f"A flashcard labelled {t} turned up between two volumes about the history of {w}."])[d]
        table=r.choice(FACTS[d])
        (k,j),(l,p)=[s.split() for s in r.sample(table.split('|'),2)]
        if j==p:return pools(r,d,c,i)
        prompt,gold=r.choice([(f"Study card: {k} → {j}, {l} → {p}. Which label follows {k}? Reply with one word.",j),
                              (f"The list pairs {k} with {j} and {l} with {p}. Which word belongs with {l}? One word only.",p),
                              (f"Glossary entries are {t} and {z}. Copy the alphabetically earlier entry. Give just that word.",min(t,z))])
    elif c=='math':
        options=([f"The kiosk stocked {n} {item} before lunch and received another {m} that afternoon, reaching {n+m}.",
                  f"A volunteer split {n*h} {item} equally among {h} teams. Each team received exactly {n}.",
                  f"The warehouse held {n+m} {item}. After shipping {m} to {u}, the staff counted {n} remaining.",
                  f"The clerk priced each of the {m} {item} at {n} cents, making the subtotal {m*n} cents.",
                  f"Of the {n*h} {item} in storage, exactly one in every {h} was damaged, leaving {n*(h-1)} intact.",
                  f"The rectangle measures {n} metres by {m} metres. Its perimeter is {2*(n+m)} metres."],
                  [f"Starting with {n+m*h} {item}, the teacher handed out {m} to each of {h} groups and retained {n}.",
                   f"Placing {n} {item} on each shelf fills {h} shelves and uses {n*h} in total."])[d]
        prompt,gold=r.choice([(f"{x} divides {m*h} {item} equally between {h} tables. How many per table? Digits only.",m),
            (f"A box has {n} {item}. Add {m} then remove {h}. How many remain? Answer in digits only.",n+m-h),
            (f"A rectangle has sides {m} cm and {n} cm. What is its area in square centimetres? Digits only.",m*n),
            (f"I double {n} then subtract {m}. What is the result? Give only the integer.",2*n-m)])
    else:
        options=([f"After changing {f} to {g}, update every reference in the module and rerun the tests.",
            f"The JSON fixture contains two distinct keys, \"{f}\" and \"{g}\", whose spelling must match exactly.",
            f"Updating the comment above `{f} = {n}` leaves the assignment itself completely unchanged.",
            f"The parser reports an unexpected delimiter after {g} on line {n} of the configuration file.",
            f"In Python, calling '{f}'.upper() yields '{f.upper()}', while lower() on '{g}' produces '{g.lower()}'.",
            f"Put {f} inside the loop and reset {g} before opening the next input stream."],
            [f"The debugger paused when {f} crossed {n}, although the previous trace had stopped at {m}.",
             f"An older plugin expects {g} in the message body and ignores the renamed field {f}."])[d]
        prompt,gold=r.choice([(f"What integer does Python return for len('{f}')? Count underscores too. Reply with digits only.",len(f)),
                   (f"Python sets {f} = {n} and {g} = {m}. Evaluate {f} % {g}. Give only the integer.",n%m),
                   (f"In Python, what does '{g}'.lower() return? Give just the string without quotes.",g.lower()),
                   (f"In Python, what is the first character of '{f}'? Give only that character with matching case.",f[0]),
                   (f"Python assigns {g} = {n}. What is {g} // {h}? Reply with the integer only.",n//h)])
    return r.choice(options),prompt,str(gold)

def generate():
    r=random.Random(SEED)
    out={}
    chats=[]
    seen=set()
    for d,split in enumerate(('train','dev')):
        rows=[]
        for c in CATS:
            for i in range((540,40)[d]):
                while True:
                    text,prompt,gold=pools(r,d,c,i)
                    if not d and i<50:text=prompt+' Answer: '+gold
                    candidate=prompt if i>=500 else text
                    if (candidate not in seen and prompt not in seen and
                       (i>=500 or 12<=len(text.split())<=26)):break
                seen.update([candidate,prompt])
                if i>=500:chats.append((c,f'chat-{c}-{i-499:03}',prompt,gold))
                else:rows.append((c,f'{split}-{c}-{i+1:03}',text))
        r.shuffle(rows)
        out[split+'.tsv']=(['category','id','text'],rows)
    r.shuffle(chats)
    out['train_chat.tsv']=(['category','id','prompt','gold'],chats)
    return out

if __name__=='__main__':
    for fn,(head,rows) in generate().items():
        s=io.StringIO()
        w=csv.writer(s,delimiter='\t',lineterminator='\n')
        w.writerow(head)
        w.writerows(rows)
        raw=s.getvalue().encode()
        if '--check' in sys.argv:assert raw==(ROOT/fn).read_bytes()
        else:(ROOT/fn).write_bytes(raw)
        print(fn,len(rows),hashlib.sha256(raw).hexdigest())
