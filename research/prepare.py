"""Regenerate the two fixed PUD panels from their public inputs."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

LANG = dict(zh='Chinese', ja='Japanese', en='English', ar='Arabic',
            fr='French', ko='Korean')
FIT = [654,834,71,201,909,767,868,482,164,606,711,807,513,363,902,526]
TEST = [790,128,378,721,626,427,86,501,537,848,822,592]
HASHES = {
    'fit':'2dab1c2e77e1136e10bf313d4b5c313818a37918daa04a4ee0b8c6fce650b4be',
    'test':'9ffd07270fc53e548382713613700ebb7d8f3b80557198ec70fa24ba992ba301',
}
PAIRS = [
("图书馆的管理员把两本旧书放在窗边的桌子上。","圖書館的管理員把兩本舊書放在窗邊的桌子上。"),
("这家餐厅每天早上七点开始供应热豆浆和面包。","這家餐廳每天早上七點開始供應熱豆漿和麵包。"),
("医生建议小朋友多喝水，晚上早点睡觉。","醫生建議小朋友多喝水，晚上早點睡覺。"),
("火车进站前，乘客们已经准备好了行李。","火車進站前，乘客們已經準備好了行李。"),
("她打开电脑，发现昨天的文件还没有保存。","她打開電腦，發現昨天的文件還沒有保存。"),
("学校决定把运动会改到下个星期举行。","學校決定把運動會改到下個星期舉行。"),
("这条街上有一家卖鲜花的小店，周日休息。","這條街上有一家賣鮮花的小店，週日休息。"),
("我们把钥匙忘在厨房里，只好请邻居帮忙。","我們把鑰匙忘在廚房裡，只好請鄰居幫忙。")]
NAMES = [
("The first speaker is {} and the second will be introduced after lunch.","林雨桐","Lin Yutong"),
("A note from {} was left on the kitchen table beside the keys.","周晓岚","Zhou Xiaolan"),
("The book by {} has a bright blue cover and a map inside.","許文澤","Xu Wenze"),
("Please tell {} that the train is now due at platform five.","王子涵","Wang Zihan"),
("The form lists {} as the person to call in an emergency.","陳思遠","Chen Siyuan"),
("We met {} at the entrance to the new science museum.","杨嘉宁","Yang Jianing"),
("The email from {} said the event had been moved to Friday.","劉明軒","Liu Mingxuan"),
("The ticket for {} is still waiting at the front desk.","赵若安","Zhao Ruoan")]

def main():
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled')
    corpus = Path('corpus')
    corpus.mkdir(exist_ok=True)
    data = {}
    for lang,name in LANG.items():
        path = corpus / f'{lang}_pud.conllu'
        if not path.is_file():
            url = (f'https://raw.githubusercontent.com/UniversalDependencies/UD_{name}-PUD/'
                   f'r2.16/{lang}_pud-ud-test.conllu')
            with urlopen(url,timeout=90) as f:
                content = f.read()
            if len(content) < 10000:
                raise ValueError(path)
            path.write_bytes(content)
        data[lang] = [s[9:].strip() for s in path.read_text(encoding='utf8').splitlines()
                      if s.startswith('# text = ')]
        assert len(data[lang]) == 1000
    assert not (set(FIT) & set(TEST))
    for tag, indices in [('fit',FIT),('test',TEST)]:
        payload = ''.join(data[lang][i]+'\n' for i in indices for lang in LANG).encode()
        assert hashlib.sha256(payload).hexdigest() == HASHES[tag], tag
        (corpus / f'{tag}.txt').write_bytes(payload)
        print(tag, len(indices)*len(LANG), 'verified')

if __name__=='__main__':
    main()
