from datetime import datetime

import pytest

from eventsift.timewords import UnknownTime, read

NOW = datetime(2026, 12, 28, 10, 0)  # 周一
d = lambda m, day, h=0, mi=0: datetime(2026 if m == 12 else 2027, m, day, h, mi)  # noqa: E731


@pytest.mark.parametrize(("text", "start", "end"), [
    ("今天别打扰我", None, d(12, 29)),
    ("今天之内别打扰我", None, d(12, 29)),
    ("下午三点前谁都别烦我", None, d(12, 28, 15)),
    ("三点之前别吵", None, d(12, 28, 15)),
    ("一个小时内静音", None, d(12, 28, 11)),
    ("接下来两个半小时别响", None, d(12, 28, 12, 30)),
    ("半小时别出声", None, d(12, 28, 10, 30)),
    ("四十分钟内别吵", None, d(12, 28, 10, 40)),
    ("这三天里银行的都告诉我", None, d(12, 31, 10)),
    ("这周只有导师才提醒", None, d(1, 4)),
    ("本月都别响", None, d(1, 1)),
    ("下周先别提醒", d(1, 4), d(1, 11)),
    ("周末两天谁也别来烦我", d(1, 2), d(1, 4)),
    ("后天中午之前别响", None, d(12, 30, 12)),
    ("明天别打扰我", d(12, 29), d(12, 30)),
    ("明天上午静音", d(12, 29, 6), d(12, 29, 12)),
    ("今晚别吵我", d(12, 28, 18), d(12, 29, 6)),
    ("周三之前别提醒", None, d(12, 30)),
    ("到周五都别提醒", None, d(1, 2)),
    ("一直到十二月三十一号都盯着", None, d(1, 1)),
    ("1月5日别打扰", d(1, 5), d(1, 6)),
    ("现在开始到十二点全部静音", None, d(12, 28, 12)),
    ("从现在到晚上八点静音", None, d(12, 28, 20)),
    ("下午两点到四点开会，别响", d(12, 28, 14), d(12, 28, 16)),
    ("明天上午九点到十一点半别响", d(12, 29, 9), d(12, 29, 11, 30)),
    ("今晚十点到明早七点别响", d(12, 28, 22), d(12, 29, 7)),
    ("明天开始快递的都汇总", d(12, 29), None),
    ("下午五点以后别提醒工作群", d(12, 28, 17), None),
    ("先安静一会儿", None, d(12, 28, 11)),
    ("让我清静会儿", None, d(12, 28, 11)),
    ("这会儿别找我", None, d(12, 28, 11)),
    ("安静一会", None, d(12, 28, 11)),
    ("我睡会儿，半小时别吵", None, d(12, 28, 10, 30)),
])
def test_one_off(text, start, end):
    s = read(text, NOW.timestamp())
    f = lambda t: t and datetime.fromtimestamp(t)  # noqa: E731
    assert (f(s.start), f(s.end), s.daily) == (start, end, None)


@pytest.mark.parametrize(("text", "a", "b"), [
    ("每天晚上十一点到早上七点不要响", "23:00", "07:00"),
    ("每天十二点半到一点半静音", "12:30", "13:30"),
    ("每天十一点到七点别响", "23:00", "07:00"),
    ("每晚十点到六点半安静", "22:00", "06:30"),
    ("夜里十二点到六点别响", "00:00", "06:00"),
    ("晚上十一点以后到第二天八点别出声", "23:00", "08:00"),
    ("每天22:30-07:00免打扰", "22:30", "07:00"),
    ("每天下午两点到五点静音", "14:00", "17:00"),
    ("每天早上八点到十点别响", "08:00", "10:00"),
    ("每天晚上别打扰我", "18:00", "06:00"),
])
def test_daily(text, a, b):
    s = read(text, NOW.timestamp())
    assert s.daily and (s.start, s.end) == (None, None)
    assert tuple(f"{x // 60:02d}:{x % 60:02d}" for x in s.daily) == (a, b)


@pytest.mark.parametrize("text", [
    "球友群别吵我", "以后只有妈妈找我才提醒", "快递的消息晚上一起看就行", "快递晚点再说", "第一条规则删了", "两个群都别提醒", "一有动静就告诉我", "昨天那种广告别给我看", "快递等会儿再看", "学生会的消息都汇总", "这会议群别吵我",
])
def test_no_deadline(text):
    s = read(text, NOW.timestamp())
    assert (s.start, s.end, s.daily) == (None, None, None)


@pytest.mark.parametrize("text", ["放假期间别提醒", "二月三十号之前别响", "每天八点静音", "今天凌晨别响", "过一会儿别吵我"])
def test_admits_when_it_cannot_tell(text):
    with pytest.raises(UnknownTime):
        read(text, NOW.timestamp())
