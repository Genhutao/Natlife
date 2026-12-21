"""User-only Chinese conversations about ordinary life.

Each topic has two related facts, a and b, about a subject p. A real change
keeps the old b available for retrospective questions. Correcting a slip or
withdrawing a claim is different: the mistaken value is never a valid answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from string import Formatter

from .participant_lessons import Participant
from .timeline import symbols


def _words(text: str) -> tuple[str, ...]:
    return tuple(text.split())


@dataclass(frozen=True)
class _Fact:
    values: tuple[str, ...]
    tell: str
    ask: str


@dataclass(frozen=True)
class _Topic:
    name: str
    subjects: tuple[str, ...]
    a: _Fact
    b: _Fact
    together: str
    update: str
    earlier: str
    reverse: str
    # Questions in (a,b) and (b,a) order, then (old b,new b) and its inverse.
    pair: tuple[str, str]
    history: tuple[str, str]


_PEOPLE = _words(
    "我 你 小安 小乔 小马 小郑 阿南 盼盼 阿文 田甜 陆扬 老罗 潘姐 何师傅 汪姨 齐哥 小石头 "
    "林弈 罗宇 宋暖 乐文 米粒 阿毛 嘉宁 小白 杨帆 沈乐 周思远 许清清 蓝小川 于一诺 顾明辉 "
    "老范 小徐 佳佳 严老师 陈彤 小吴 阿灿 阿泽 小卓 童心 小孟 柯晓 小易 郭亮 田野 王阿姨"
)
_ROLES = _words("我 你 班长 组长 队长 店长 领队 团长 社长 教练 房东 班主任")
_CITIES = _words(
    "大理 常州 南通 桂林 成都 兰州 重庆 上海 漳州 湛江 济宁 南京 贵阳 南昌 珠海 杭州 哈尔滨 "
    "西安 深圳 北京 昆明 武汉 郑州 西宁 烟台 合肥 福州 长沙 太原 唐山 银川 海口 苏州 泉州"
)
_WEEK = _words("周一 周二 周三 周四 周五 周六 周日")
_MONTH = _words("一号 三号 五号 六号 八号 九号 十号 十二号 十五号 十六号 十八号 二十号 二十三号 二十五号 二十八号")
_TIMES = _words(
    "早上八点 上午九点半 上午十点 十一点半 中午十二点 下午一点 下午两点半 下午三点一刻 "
    "下午四点 下午五点半 傍晚六点 晚上七点 早上8点半 上午10点半 下午2点 晚上7点半"
)
_COLORS = _words("红色 蓝色 亮黄色 浅灰色 淡紫色 墨绿 米白 天蓝 藕粉 奶白色 藏青 绿色 橘色 黑色 深棕色 雾蓝色")


_TOPICS = (
    _Topic(
        "name",
        _ROLES,
        _Fact(
            _words("叶宁 赵平 程小满 方予安 夏晓荷 宋宇航 谷远 江一帆 任文斌 陈秀娟 宋博 吴晴许 李念 周晚晴 林欣然 杨子墨 黄涛 苏瑞 冯山"),
            "{p}叫{a}|{p}大名叫{a}|{p}身份证上的名字是{a}|说到本名，{p}叫{a}",
            "{p}真名叫啥|{p}的大名呢|{p}本名叫什么|还记得{p}的全名吗",
        ),
        _Fact(
            _words("小鹿 大熊 皮皮 阿梨 小竹 叮当 小耳朵 毛毛 六六 大饼 橙子 多多 肉松 阿福 小圆 阿树 暖暖 芝麻 小夏天 圆仔 豆花"),
            "大家平时喊{p}{b}|{p}的小名叫{b}|熟了都管{p}叫{b}|{p}有个小名叫{b}",
            "平时怎么叫{p}|大家都喊{p}啥|{p}现在的小名是啥|熟人管{p}叫什么",
        ),
        "{p}大名叫{a}，平时都叫{b}|{p}的小名是{b}，真名叫{a}|{p}本名{a}，小名{b}",
        "现在大家改口叫{p}{b}了|{p}换了个小名，叫{b}|以后就喊{p}{b}吧，之前那个不用了",
        "一开始大家喊{p}什么|以前怎么称呼{p}的|{p}原来的小名呢",
        "现在大家管谁叫{b}|谁的小名叫{b}|{b}是谁现在的小名",
        ("{p}大名小名分别叫啥", "{p}小名和真名呢"),
        ("以前和现在都怎么喊{p}", "现在怎么喊{p}，以前呢"),
    ),
    _Topic(
        "home",
        _PEOPLE,
        _Fact(
            _CITIES,
            "{p}老家在{a}|{p}是{a}人|{p}是从{a}老家出来的|{a}是{p}的老家",
            "{p}老家哪儿的|{p}是哪儿人|还记得{p}老家在哪吗|{p}是哪的人来着",
        ),
        _Fact(
            _CITIES,
            "{p}现在住{b}|{p}在{b}定居了|{p}这几年一直住在{b}|{b}是{p}现在住的城市",
            "{p}现在哪儿住|{p}现在住哪座城|{p}住哪儿来着|{p}现在在哪儿生活",
        ),
        "{p}是{a}人，现在住在{b}|{p}住{b}，老家其实在{a}|{p}老家{a}，常住地{b}",
        "{p}又搬了，现在住{b}|最近{p}搬去{b}住了|{p}搬家啦，新家在{b}",
        "{p}搬家前住哪|{p}原先在哪儿住|最开始说{p}住哪来着",
        "现在谁住{b}|谁现在定居在{b}|住在{b}的是谁",
        ("{p}老家在哪，现在又住哪", "{p}住哪儿，老家呢"),
        ("{p}从哪儿搬到哪儿了", "{p}搬去哪了，原来住哪"),
    ),
    _Topic(
        "birthday",
        _PEOPLE,
        _Fact(
            _words("一月八号 二月十九号 三月一日 三月十五 四月十号 五月二十号 六月六号 七月十二日 八月二号 九月九号 十月三号 十一月五号 十二月廿六 3月22日 5月16号 8月31号 12月17日"),
            "{p}的生日是{a}|{p}过生日那天是{a}|{a}是{p}生日|{p}每年{a}过生日",
            "{p}生日几月几号|哪天是{p}生日|{p}什么时候过生日|{p}的生日还记得吗",
        ),
        _Fact(
            _words("滑板 胶片相机 电子书 机械键盘 香水 露营灯 乐高积木 蓝牙音箱 手表 无线耳机 新球鞋 彩铅 吉他 手冲壶 棒球帽 毛绒熊"),
            "{p}过生日想要{b}|{p}最想收到的生日礼物是{b}|说到生日礼物，{p}想要{b}",
            "{p}生日想要啥|{p}现在想收什么生日礼物|{p}过生日想要什么来着",
        ),
        "{p}是{a}过生日，想要{b}|{p}想收{b}当生日礼物，生日是{a}|{p}的生日在{a}，这回最想要{b}",
        "{p}改主意了，这次生日想要{b}|{p}的生日愿望变了，想收{b}|生日礼物嘛，{p}现在更想要{b}",
        "{p}一开始想要啥生日礼物|{p}原本过生日想收什么",
        "谁过生日想要{b}|现在谁想收{b}当生日礼物",
        ("{p}几号过生日，想要啥", "{p}想收什么，生日是哪天"),
        ("{p}生日原想要啥，现在呢", "{p}现在过生日想要啥，之前呢"),
    ),
    _Topic(
        "work",
        _PEOPLE,
        _Fact(
            _words("插画师 木匠 会计 摄影师 幼师 程序员 甜点师 建筑师 编辑 花艺师 导游 快递员 咖啡师 调音师 维修工 设计师 宠物美容师"),
            "{p}现在当{a}|{p}的职业是{a}|{p}当了好几年{a}|{p}干的是{a}这行",
            "{p}干哪行的|{p}是做什么工作的|{p}职业是啥|{p}干啥工作的",
        ),
        _Fact(
            _CITIES,
            "{p}在{b}上班|{p}工作的城市是{b}|{p}一直在{b}工作|{p}的工作地点在{b}",
            "{p}在哪上班|{p}在哪个城市工作|{p}现在在哪儿工作来着",
        ),
        "{p}在{b}当{a}|{p}是个{a}，在{b}上班|{p}干{a}这行，工作地点在{b}",
        "{p}调到{b}工作了|{p}现在换到{b}上班了|工作地点变了，{p}现在在{b}上班",
        "{p}之前在哪上班|{p}原来在哪儿工作",
        "谁在{b}上班|现在在{b}工作的是谁",
        ("{p}干哪行，在哪儿上班", "{p}在哪工作，做啥的"),
        ("{p}以前在哪上班，现在呢", "{p}现在在哪工作，原先呢"),
    ),
    _Topic(
        "trip",
        _PEOPLE,
        _Fact(
            _CITIES,
            "{p}这趟打算去{a}|{p}下次旅行要去{a}|{p}这回定了去{a}玩|{p}这次的目的地是{a}",
            "{p}打算去哪儿玩|{p}这趟去哪|{p}这回要去哪个城市|{p}准备去哪来着",
        ),
        _Fact(
            _WEEK,
            "{p}这次{b}出发|{p}定在{b}动身|{p}是{b}走，这趟票买好了|出发那天，{p}选了{b}",
            "{p}周几出发|{p}哪天走|{p}定的哪天动身|{p}星期几出门来着",
        ),
        "{p}准备{b}出发去{a}|{p}要去{a}玩，定了{b}走|{p}这趟去{a}，{b}动身",
        "{p}改签了，{b}出发|{p}这趟改成{b}走了|{p}出发的日子改到{b}了",
        "{p}原本哪天走|{p}一开始定的周几出发|{p}原计划哪天动身",
        "谁是{b}出发的|{b}走的是谁|谁定在{b}动身",
        ("{p}要去哪儿，哪天走", "{p}周几出发，去哪玩"),
        ("{p}原本哪天走，改哪天了", "{p}改成哪天出发了，本来呢"),
    ),
    _Topic(
        "visit",
        _words("装空调 换门锁 修冰箱 装宽带 做保洁 装热水器 修水管 修洗衣机 送家具 量窗帘 送床垫 取快递 洗油烟机"),
        _Fact(
            _WEEK,
            "{p}约的{a}|{p}这事排在{a}|{p}是{a}上门|约好了，{a}来{p}",
            "{p}约的周几|{p}是哪天|{p}排在星期几来着",
        ),
        _Fact(
            _TIMES,
            "{p}约的是{b}|{p}这单定在{b}|{p}的时间是{b}|{p}，人家说{b}到",
            "{p}约了几点|{p}几点来|{p}定的几点|{p}是几点钟来着",
        ),
        "{p}约了{a}{b}|{p}排在{a}，说好{b}来|{p}定的是{a}那天的{b}",
        "{p}还是那天，改成{b}来|{p}的时间换成{b}了|{p}改约到{b}，日子没变",
        "{p}原来约的几点|{p}最早说几点来|{p}没改之前定的几点",
        "约在{b}的是哪件事|{b}安排了啥|哪一单是{b}来",
        ("{p}周几，几点来", "{p}约了几点，周几"),
        ("{p}本来几点来，改到几点了", "{p}现在几点来，原来呢"),
    ),
    _Topic(
        "weekly",
        _PEOPLE,
        _Fact(
            _words("陶艺课 架子鼓课 游泳课 烘焙课 水彩课 口语课 编程课 书法课 网球课 摄影课 小提琴课 瑜伽课 吉他课 声乐课 剪辑课 街舞课"),
            "{p}报了个{a}|{p}最近在上{a}|{p}选的是{a}|{p}每周都上{a}",
            "{p}报的啥课|{p}在上什么课|{p}选的哪门课|{p}学什么课来着",
        ),
        _Fact(
            _WEEK,
            "{p}固定每{b}上课|{p}的课排在每{b}|{p}每周上一次课，就在{b}|{p}上课是每{b}",
            "{p}每周几上课|{p}固定哪天上课|{p}的课在星期几|{p}周几有课",
        ),
        "{p}每{b}上{a}|{p}选了{a}，固定每{b}去|{p}的{a}排在每{b}",
        "{p}的课换到每{b}了|调课了，{p}改成每{b}去上课|以后{p}都是{b}上课了",
        "{p}原来每周几上课|调课前{p}哪天有课",
        "谁固定{b}上课|现在每{b}有课的是谁",
        ("{p}上的啥课，周几上", "{p}周几上课，什么课"),
        ("{p}原来周几有课，现在呢", "{p}现在周几上课，以前呢"),
    ),
    _Topic(
        "monthly",
        _PEOPLE,
        _Fact(
            _MONTH,
            "{p}每月{a}发工资|{p}的发薪日是每月{a}|{p}工资每个月{a}到账|每月{a}是{p}领工资的日子",
            "{p}每月几号发工资|{p}几号领工资|{p}的发薪日是几号|{p}工资哪天到账",
        ),
        _Fact(
            _MONTH,
            "{p}每个月{b}交房租|{p}房租是每月{b}交|每月{b}是{p}交租的日子|{p}固定每月{b}付房租",
            "{p}每月几号交租|{p}几号付房租|{p}哪天交房租来着",
        ),
        "{p}每月{a}发工资，{b}交租|{p}每月{b}交房租，工资{a}到账|{p}的发薪日是每月{a}，交租日是{b}",
        "{p}以后改成每月{b}交房租|续租后，{p}交租的日子改到每月{b}了|{p}现在每月{b}付房租，跟之前不一样",
        "{p}以前几号交租|{p}原来每月哪天交房租",
        "每个月{b}交租的是谁|现在谁每月{b}付房租",
        ("{p}几号发工资，几号交租", "{p}哪天交租，几号发工资"),
        ("{p}原来几号交租，改几号了", "{p}现在几号交租，以前呢"),
    ),
    _Topic(
        "hobby",
        _PEOPLE,
        _Fact(
            _words("弹琴 练字 画漫画 打篮球 拉小提琴 插花 打鼓 刺绣 弹吉他 练瑜伽 跳街舞 吹口琴 打羽毛球 画水彩 下围棋 跳绳 下象棋"),
            "{p}有空就爱{a}|{p}平时最大的爱好是{a}|{p}空下来最喜欢{a}|{p}就喜欢{a}，天天练",
            "{p}有啥爱好|{p}有空爱干嘛|{p}平时最喜欢做什么|{p}的爱好还记得吗",
        ),
        _Fact(
            _words("十分钟 一刻钟 二十分钟 半小时 四十分钟 五十分钟 一小时 一个半小时 两个小时 25分钟 45分钟"),
            "{p}每天抽{b}练习|{p}一般每天练{b}|{p}每天花{b}练习自己的爱好",
            "{p}每天练多久|{p}一天练多长时间|{p}每天花多久练习",
        ),
        "{p}喜欢{a}，每天练{b}|{p}的爱好是{a}，每天固定练{b}|{p}最爱{a}，每天都抽{b}练习",
        "{p}调了下安排，现在每天练{b}|{p}现在改成一天练{b}了",
        "{p}以前一天练多久|{p}之前每天练多长时间",
        "谁每天要练{b}|谁现在一天练{b}",
        ("{p}喜欢干嘛，一天练多久", "{p}每天练多久，爱好是啥"),
        ("{p}以前每天练多久，现在呢", "{p}现在一天练多久，原来呢"),
    ),
    _Topic(
        "commute",
        _PEOPLE,
        _Fact(
            _words("坐公交 骑电动车 步行 开车 骑自行车 坐地铁 打车 坐班车 拼车 骑摩托"),
            "{p}平时{a}上班|{p}上班都是{a}去的|{p}每天{a}去单位|{p}去公司一般都{a}",
            "{p}怎么去上班|{p}平时咋去公司|{p}平常怎么通勤",
        ),
        _Fact(
            _words("六点 六点一刻 六点半 六点四十 七点 七点十分 七点半 七点四十五 八点 八点二十 八点半 九点 7点35分 8点15分"),
            "{p}上班一般早上{b}出门|{p}工作日早上{b}就出发了|{p}每天去上班是早上{b}出门",
            "{p}早上几点出门上班|{p}上班几点出发|{p}平时几点出门去公司",
        ),
        "{p}早上{b}出门，{a}去上班|{p}平时{a}上班，早上{b}出发|{p}都是早上{b}出门{a}去单位",
        "{p}上班改成早上{b}出门了|现在{p}工作日改到早上{b}出发|{p}换了班次，以后早上{b}出门上班",
        "{p}原来几点出门上班|{p}以前早上几点去上班",
        "谁早上{b}出门上班|现在上班{b}出发的是谁",
        ("{p}怎么去上班，几点出门", "{p}几点出发，怎么去公司"),
        ("{p}以前几点出门上班，现在呢", "{p}上班现在几点出门，原来呢"),
    ),
    _Topic(
        "meet",
        _words("同学聚会 乐队排练 拍毕业照 读书会 亲子活动 同事聚餐 小组讨论 露营 徒步 骑行 春游 志愿活动 校友会 采风 观鸟"),
        _Fact(
            _words("东门 北广场 地铁口 大钟底下 南门口 老车站 操场边 图书馆门口 公园西门 天桥下 喷泉旁边 咖啡店门口 钟楼下 便利店门口"),
            "{p}在{a}集合|{p}那天约好在{a}碰头|{p}的集合地点是{a}|{p}就到{a}会合",
            "{p}在哪碰头|{p}去哪儿集合|{p}约在哪儿见面来着",
        ),
        _Fact(
            _TIMES,
            "{p}得{b}碰头|{p}约好了{b}集合|{p}的集合时间是{b}|{p}，咱们{b}见",
            "{p}几点集合|{p}几点见|{p}说好几点碰头",
        ),
        "{p}约在{a}，{b}集合|{p}那天{b}在{a}碰头|{p}就定在{b}，到{a}集合",
        "{p}碰头时间改到{b}了|{p}还是老地方见，改成{b}|{p}换了时间，{b}集合",
        "{p}本来几点集合|{p}原来约好几点见",
        "{b}集合是去干嘛|哪场活动是{b}碰头",
        ("{p}在哪集合，几点", "{p}几点见，在哪碰头"),
        ("{p}原定几点集合，后来呢", "{p}现在几点见，原来呢"),
    ),
    _Topic(
        "cat",
        _words("橘猫 狸花猫 小白猫 小黑猫 奶牛猫 三花猫 灰猫 布偶猫 玳瑁猫 暹罗猫"),
        _Fact(
            _words("板栗 豆皮 柠檬 布丁 枣糕 肉包 乌龙 饭团 面条 奶糖 飞飞 元宝 摩卡 果冻 松松 小豆子 芋泥 饺子 桂圆 拿铁"),
            "那只{p}叫{a}|{p}的名字是{a}|给{p}取了个名叫{a}|{a}是那只{p}的名字",
            "{p}叫啥|{p}叫什么名字|给{p}取的啥名|那只{p}叫啥来着",
        ),
        _Fact(
            _words("毛线球 纸团 玩具鱼 羽毛棒 小皮球 布老鼠 纸箱子 逗猫棒 铃铛球 小毛毯 纸袋 猫隧道"),
            "{p}最爱玩{b}|{p}最喜欢的玩具是{b}|{p}就爱摆弄那个{b}|{p}最喜欢拿{b}玩",
            "{p}最爱玩啥|{p}最喜欢哪个玩具|{p}最喜欢玩什么来着",
        ),
        "{p}叫{a}，最爱玩{b}|那只{p}最喜欢{b}，名字叫{a}|{p}名叫{a}，最喜欢的玩具是{b}",
        "最近{p}又换了新欢，最爱玩{b}|{p}玩腻了原来的，现在最喜欢{b}|这两天{p}改玩{b}了，这才是它的新宠",
        "{p}以前最爱玩啥|{p}一开始最喜欢哪个玩具",
        "哪只猫现在最爱玩{b}|最喜欢{b}的是哪只猫",
        ("{p}叫啥，喜欢玩什么", "{p}爱玩啥，名字呢"),
        ("{p}原来爱玩啥，现在呢", "{p}现在最爱玩啥，之前呢"),
    ),
    _Topic(
        "storage",
        _words("钥匙包 眼镜盒 手账本 相机包 耳机 充电线 围巾 保温杯 雨伞 画笔袋 证件袋 记事本 鼠标 手套 钱包 音乐播放器 手表"),
        _Fact(
            _COLORS,
            "{p}是{a}的|我那{p}是{a}的|{p}的颜色是{a}|我买的{p}选了{a}的",
            "{p}啥颜色|{p}是什么色的|还记得{p}的颜色吗",
        ),
        _Fact(
            _words("书桌上 床头柜里 玄关架上 第三个抽屉里 客厅茶几上 餐桌边 沙发上 衣柜顶层 白纸箱里 书柜最下面 电脑旁边 窗台上 背包里 门口的柜子里 电视柜上"),
            "{p}我放{b}了|{p}在{b}|我把{p}搁在{b}了|在{b}能找到{p}",
            "{p}在哪|我把{p}放哪了|{p}上哪找|{p}搁哪儿来着",
        ),
        "{a}的{p}在{b}|{p}是{a}的，我放{b}了|我把{p}搁在{b}了，{a}的那个",
        "我又把{p}挪到{b}了|{p}换了个地儿，放{b}了|刚收拾完，{p}现在在{b}",
        "{p}最初放哪|{p}挪之前在哪儿|还没动的时候{p}搁哪",
        "{b}现在放着什么|我把什么放在{b}了|现在{b}有啥来着",
        ("{p}什么颜色，放在哪", "{p}在哪，什么色的"),
        ("{p}从哪挪到哪了", "{p}现在在哪，原来呢"),
    ),
    _Topic(
        "breakfast",
        _PEOPLE,
        _Fact(
            _words("煎饼 茶叶蛋 肉包子 三明治 炒粉 鸡蛋灌饼 烧麦 牛肉面 全麦吐司 锅贴 紫米饭团 烤红薯 油条 肠粉 鲜肉馄饨 玉米"),
            "{p}早餐一般吃{a}|{p}早上惯吃{a}|{p}的早饭通常是{a}|{p}早饭最常吃{a}",
            "{p}早饭常吃啥|{p}一般吃什么早餐|{p}早上习惯吃什么",
        ),
        _Fact(
            _words("豆浆 热牛奶 燕麦奶 拿铁 黑咖啡 奶茶 柠檬水 蜂蜜水 红茶 核桃露 酸奶 橙汁 温水 热可可 花生奶"),
            "{p}早餐通常喝{b}|{p}吃早饭习惯配{b}|{p}每天早上都喝{b}|{p}早饭爱喝{b}",
            "{p}早上一般喝啥|{p}早饭配什么喝|{p}早餐习惯喝什么",
        ),
        "{p}早饭经常吃{a}，喝{b}|{p}早餐一般是{b}配{a}|{p}习惯早上吃{a}，再来杯{b}",
        "{p}最近早餐改喝{b}了|{p}早饭换了饮料，现在喝{b}|从这周起{p}早上换成喝{b}了",
        "{p}以前早饭喝啥|{p}原本早餐配什么喝",
        "谁早餐喝{b}|谁早上习惯喝{b}|早饭喝{b}的是谁",
        ("{p}早饭吃啥喝啥", "{p}早餐喝啥，吃啥"),
        ("{p}早餐以前喝啥，现在呢", "{p}现在早上喝啥，以前呢"),
    ),
)

_ASIDES = (
    "等一下，我回个消息。", "刚才有人敲门。", "外面风好大啊", "我差点忘了还在烧水。",
    "手机差点没电。", "我去倒杯水", "等我翻一下聊天记录。", "我打字有点慢哈哈",
    "刚才信号有点差", "我接了个电话。", "好啦，接着聊", "对了，窗外下雨了。",
    "这两天事真多。", "我得找张纸记一下。", "等我一下啊", "好，想起来了。",
)
_LEADS = ("", "", "", "", "对了，", "跟你说，", "我想起来了，", "嗯，", "还有啊，")
_CORRECT = ("哎写错了，", "不对，我记岔了，", "等等，刚那句说错了，", "打错字了，应该是")
_FOLLOW = ("那{p}呢", "{p}呢", "还有{p}呢", "那{p}的呢", "说错了，问的是{p}")
_NOW = ("现在呢", "后来呢", "那现在呢", "改了以后呢")
_BEFORE = ("那之前呢", "原来呢", "一开始呢", "那最早呢")
_WITHDRAW = (
    "等等，刚发的这句我记错了，先当我没说。",
    "撤回上一句，弄混了，我再去问问。",
    "啊不对，最后这句有误，先别记。",
)
_MODES = ("first", "current", "earlier", "pair", "history", "reverse", "follow", "contrast")
_FAMILIES = {f"everyday_{t.name}_{m}": (t, m) for t in _TOPICS for m in _MODES}
_FORMATTER = Formatter()


@dataclass
class _Line:
    text: str
    spans: dict[str, tuple[int, int]]


def _pick(rng, forms):
    return rng.choice(forms.split("|"))


def _statement(rng, forms, words, lead=None):
    # Use the occurrence in the template, even when a lead also mentions 我 or 你.
    text = rng.choice(_LEADS) if lead is None else lead
    spans = {}
    for literal, key, _, _ in _FORMATTER.parse(_pick(rng, forms)):
        text += literal
        if key:
            spans[key] = (len(text), len(text) + len(words[key]))
            text += words[key]
    return _Line(text + rng.choice(("", "", "。", "。", "！")), spans)


def _subject_pair(rng, topic):
    pool = topic.subjects
    if "我" not in pool:
        return rng.sample(pool, 2)
    # Keep both speakers common without always putting the speaker in focus.
    a, b = rng.sample(pool[2:], 2)
    return rng.choice((("我", a), ("我", b), ("我", "你"), ("你", a), ("你", "我"), (a, "我"), (a, b), (a, "你")))


def _bindings(rng, topic):
    people = _subject_pair(rng, topic)
    # A hometown or payday can also be a residence or rent day. Draw from one
    # pool in those cases so that the two slots still require disambiguation.
    if topic.a.values == topic.b.values:
        values = rng.sample(topic.a.values, 8)
        first, second = values[:4], values[4:]
    else:
        first = rng.sample(topic.a.values, 4)
        second = rng.sample(topic.b.values, 4)
    return [
        dict(p=p, a=first[i], b=second[i], old_a=first[i + 2], old_b=second[i + 2])
        for i, p in enumerate(people)
    ]


def _episode(rng, topic, words, focus, style):
    """Keep corrections adjacent, but let other topics intervene before a real change."""
    forms = {"a": topic.a.tell, "b": topic.b.tell}
    other = "b" if focus == "a" else "a"
    if style in ("single", "omit"):
        key = focus if style == "single" else other
        line = _statement(rng, forms[key], words)
        return [(line,)], {key: line}

    if style in ("correct", "withdraw"):
        separate = _statement(rng, forms[other], words)
        initial = {**words, focus: words["old_" + focus]} if style == "correct" else words
        before = _statement(rng, forms[focus], initial)
        sources = {other: separate}
        if style == "correct":
            after = _statement(rng, forms[focus], words, rng.choice(_CORRECT))
            sources[focus] = after
        else:
            after = _Line(rng.choice(_WITHDRAW), {})
        groups = [(separate,), (before, after)]
        rng.shuffle(groups)
        return groups, sources

    initial = {**words, "b": words["old_b"]} if style == "change" else words
    if rng.randrange(2):
        together = _statement(rng, topic.together, initial)
        groups = [(together,)]
        sources = {"a": together, "b": together}
    else:
        sources = {key: _statement(rng, forms[key], initial) for key in ("a", "b")}
        groups = [(sources["a"],), (sources["b"],)]
        rng.shuffle(groups)
    if style == "change":
        sources["old_b"] = sources["b"]
        sources["b"] = _statement(rng, topic.update, words, "")
        groups.append((sources["b"],))
    return groups, sources


def _question(rng, topic, mode, focus, main, other):
    """Return an optional user question as context, the actual question and span order."""
    prior = None
    if mode == "contrast":
        now = rng.randrange(2)
        ask = topic.earlier if now else topic.b.ask
        prior = _Line(_pick(rng, ask).format(**main) + "？", {})
        form = rng.choice(_NOW if now else _BEFORE)
        keys = ("b",) if now else ("old_b",)
    elif mode == "follow":
        # The previous question is itself a user turn. Its answer is never
        # supplied. The subject changes and the requested attribute carries over.
        ask = topic.a.ask if focus == "a" else topic.b.ask
        prior = _Line(_pick(rng, ask).format(**other) + "？", {})
        form = rng.choice(_FOLLOW)
        keys = (focus,)
    elif mode in ("pair", "history"):
        order = rng.randrange(2)
        form = (topic.pair if mode == "pair" else topic.history)[order]
        keys = ("a", "b") if mode == "pair" else ("old_b", "b")
        if order:
            keys = keys[::-1]
    elif mode == "reverse":
        form, keys = _pick(rng, topic.reverse), ("p",)
    elif mode == "earlier":
        form, keys = _pick(rng, topic.earlier), ("old_b",)
    else:
        form = _pick(rng, topic.a.ask if focus == "a" else topic.b.ask)
        keys = (focus,)
    question = form.format(**main)
    if prior is None:
        lead = rng.choice(("", "", "", "", "对了，", "那", "问下，"))
        if not question.startswith(lead):
            question = lead + question
    return prior, question + rng.choice(("？", "？", "？", "")), keys


def _label(word):
    return {"我": "peer", "你": "self"}.get(word, "copy")


def sample(rng: Random) -> Participant:
    """Sample one exchange. All offsets refer to the final unmodified user turns."""
    topic = rng.choice(_TOPICS)
    mode = rng.choices(_MODES, weights=(15, 20, 10, 14, 9, 14, 12, 6))[0]
    focus = rng.choice(("a", "b")) if mode in ("follow", "pair") else ("a" if mode == "first" else "b")
    main, other = _bindings(rng, topic)
    prior, question, keys = _question(rng, topic, mode, focus, main, other)

    # Draw the question before deciding whether its evidence will be supplied.
    missing = mode in ("first", "current", "reverse", "follow") and rng.random() < 0.19
    if missing:
        style = rng.choice(("omit", "omit", "withdraw"))
    elif mode in ("history", "earlier", "contrast"):
        style = "change"
    elif mode == "pair":
        style = rng.choice(("plain", "plain", "correct", "change"))
    else:
        style = rng.choice(("single", "single", "plain", "plain", "correct", "change", "change"))
    target, evidence = _episode(rng, topic, main, focus, style)
    other_style = rng.choice(("single", "single", "plain", "change", "correct"))
    distractor, _ = _episode(rng, topic, other, focus, other_style)
    streams = [target, distractor]
    count = sum(len(group) for stream in streams for group in stream) + int(prior is not None)
    extras = min(9 - count, rng.choice((0, 0, 0, 1, 1, 2, 3)))
    streams.extend([(_Line(text, {}),)] for text in rng.sample(_ASIDES, extras))
    lines = []
    while streams:
        stream = rng.choice(streams)
        lines.extend(stream.pop(0))
        if not stream:
            streams.remove(stream)
    if prior is not None:
        lines.append(prior)

    answers = []
    label = "missing"
    if not missing:
        for key in keys:
            line = evidence["b" if key == "p" else key]
            left, right = line.spans["b" if key == "old_b" else key]
            answers.append((lines.index(line), left, right))
        label = _label(main["p"]) if keys == ("p",) else "copy"
    return Participant(f"everyday_{topic.name}_{mode}", tuple(x.text for x in lines), question, tuple(answers), label)


def _check_pair(row, topic, mode, words):
    question = row.question.removesuffix("？")
    forms = topic.pair if mode == "pair" else topic.history
    # Restore canonical order for checking against the question. Source order
    # alone is uninformative: the speaker can mention either attribute first.
    match = next(
        ((i, p) for i, form in enumerate(forms) for p in topic.subjects if question.endswith(form.format(p=p))),
        None,
    )
    if match is None:
        raise ValueError("unrecognized pair question")
    i, subject = match
    first, second = words[i], words[1 - i]
    t, u = row.answers[i][0], row.answers[1 - i][0]
    if mode == "history":
        if t >= u or first not in topic.b.values or second not in topic.b.values:
            raise ValueError("incorrect history order")
        return
    if first not in topic.a.values or second not in topic.b.values:
        raise ValueError("incorrect attribute order")
    # Home cities and monthly dates share the same vocabulary in both slots.
    # If b has its own source, it is either a standalone fact or an update.
    patterns = topic.together if t == u else topic.b.tell + "|" + topic.update
    if not any(form.format(p=subject, a=first, b=second) in row.turns[u] for form in patterns.split("|")):
        raise ValueError("answer does not match the queried subject and attributes")


def audit(row: Participant) -> None:
    """Check the public supervision contract, including complete domain-specific spans."""
    if row.family not in _FAMILIES or not 2 <= len(row.turns) <= 9:
        raise ValueError("invalid topic or turn count")
    topic, mode = _FAMILIES[row.family]
    for text in (*row.turns, row.question):
        if not text.strip() or any(ch in text for ch in "{}|\0") or len(list(symbols(text))) > 64:
            raise ValueError("invalid user utterance")
    if len(set(row.turns)) != len(row.turns):
        raise ValueError("duplicate turn")
    if mode in ("follow", "contrast") and not row.turns[-1].endswith("？"):
        raise ValueError("follow-up lacks a preceding question")
    if row.answer_as == "missing":
        if row.answers or mode in ("pair", "history", "earlier", "contrast"):
            raise ValueError("invalid missing answer")
        return
    count = 2 if mode in ("pair", "history") else 1
    if len(row.answers) != count:
        raise ValueError("incorrect evidence count")
    words = []
    for t, left, right in row.answers:
        if not (0 <= t < len(row.turns) and 0 <= left < right <= len(row.turns[t])):
            raise ValueError("invalid source offsets")
        if mode in ("follow", "contrast") and t == len(row.turns) - 1:
            raise ValueError("the previous question is not an assertion")
        word = row.turns[t][left:right]
        if len(list(symbols(word))) > 8:
            raise ValueError("evidence too long")
        words.append(word)
    if len(set(words)) != count or row.answer_as != (_label(words[0]) if mode == "reverse" else "copy"):
        raise ValueError("invalid answer or perspective")
    a, b = topic.a.values, topic.b.values
    if count == 2:
        _check_pair(row, topic, mode, words)
    else:
        bank = {"reverse": topic.subjects, "first": a, "follow": a + b}.get(mode, b)
        if not all(word in bank for word in words):
            raise ValueError("expected complete subject or attribute")
