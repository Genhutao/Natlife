"""Training-only, original Mandarin contrasts for N1's three stance heads.

The mood is always the narrator's present feeling. A quoted speaker can own
the affect without being the narrator. An outer request survives a change of
speaker inside a quotation. All variation uses the caller's Random instance.
"""

from random import Random

from .stance import INTENTS, MOODS, OWNERS
from .stance_lessons import Stance
from .timeline import symbols


def _lines(text: str) -> tuple[str, ...]:
    return tuple(s for line in text.splitlines() if (s := line.strip()))


# Each situation has a mundane continuation and six possible reactions in
# MOODS order. Only the continuation supplies evidence for the affect label.
_SCENES = (
    (
        "我把直播关了。",
        "后台显示这次播了一小时零七分。",
        "刚才一屏幕的人，真有事想聊的时候却一个都找不着。",
        "这是我们最后一次同台了，我连回放都不敢点，怕又哭。",
        "凭什么把我写的段子全算到主持人头上，气得我直咬牙。",
        "一直在回想最后一句会不会让人误会，越想心里越没底。",
        "救命，居然有人把我那句口头禅做成表情包了，我笑到捶床！",
        "还好没把桌上的地址拍进去，我这口气可算顺了。",
    ),
    (
        "我去河边写生了。",
        "纸是横着铺的，桥画在右上角。",
        "画友们都在互相改画，到了我这儿就没人搭理了，好想也有个伴。",
        "以前跟外公一起来的，现在就剩那只空板凳，我画着画着眼前就糊了。",
        "围观的人擅自往我画上添了两笔，真想当场跟他吵一架。",
        "明天就得拿去评图，一想到要挨个点评我就胃里发紧。",
        "水面那道光居然被我画出来啦！我得裱起来天天欣赏嘿嘿。",
        "以为洗笔水泼画上了，掀开一看只湿了垫子，谢天谢地。",
    ),
    (
        "群里的接龙到我了。",
        "我填的是周四下午两点。",
        "别人后面都跟着个加一，我找了一圈也没找到能一起去的人。",
        "瞧见排我前面的还是她以前用的头像，想起绝交那天又想掉泪了。",
        "上回我垫的钱还没还呢又让我买单，当我冤大头啊！",
        "怕又填错格子被全群点名，我敲两个字就要回头核对一次。",
        "终于排到啦！等了三轮才轮上我，快乐得在被窝里蹬腿。",
        "后面还有空位，没耽误别人报名，这下我心里稳了。",
    ),
    (
        "我刚从排练室出来。",
        "门卡放回前台那个塑料盒了。",
        "他们一拨一拨约着去吃夜宵，怎么就没人想起叫上我呢。",
        "练了半年的双人舞改成独舞了，被撤掉的是我，眼泪快憋不住了。",
        "鼓手迟到怪我没催，真当我是他的闹钟吗？越琢磨越火。",
        "明天那个转身要是再踩到裙子怎么办，想一次手就凉一次。",
        "合声那段太爽了吧！我一路唱到楼下，根本停不下来。",
        "老师说那个空拍就是这么留的，原来我没抢拍，可算松快了。",
    ),
    (
        "我开了个双人存档。",
        "可以分屏，也能两台机子联机。",
        "邀请列表从头翻到尾，还是我一个人在这儿等人进房。",
        "上一个档是跟前任玩的，看到那两套初始装备我又鼻酸了。",
        "有人进来把我盖的房子拆了还发个笑脸，我现在血压都上来了。",
        "头一次和高手组队，我老怕拖人家后腿，手柄都快捏出汗了。",
        "哈哈哈哈我俩连摔下悬崖都同步，笑得我找不着暂停键。",
        "旧进度没被覆盖，我这一颗心终于能放回肚子里了。",
    ),
    (
        "我把电饭锅打开了。",
        "用的量杯是随锅送的那只。",
        "一个人的饭真不好煮，要是有人坐对面跟我分就好了。",
        "还是奶奶教的焖饭，可再也没法端给她尝了，想到这我就哽咽。",
        "谁又把我留到下班吃的肉全挑走了啊，真够自私的，气人！",
        "头一回做给对象爸妈吃，越闻越怕糊了，心跳得厉害。",
        "咸肉的油全渗进饭里了，香迷糊了，今天的幸福是这锅饭给的！",
        "差点以为没按启动，冒出热气来我才把心放下。",
    ),
    (
        "我收到了社团的邮件。",
        "集合地点从北门改到南门了。",
        "让各自找搭档，可我在这儿连个说得上话的人都没有。",
        "没选上领唱，明知道名额少，读到那句抱歉我还是瘪了嘴。",
        "又把没做过的事安我头上，这封信我越读越光火。",
        "附件是面谈名单，我现在连点开都不敢，就怕看不到自己。",
        "录取啦录取啦！我已经把这封信设成手机壁纸了哈哈。",
        "说不用重新提交证明了，我绷了好几天的神经可算歇了。",
    ),
    (
        "我刚剪完旅行视频。",
        "横版七分钟，竖版只有半分钟。",
        "拍了一堆风景，竟然连个跟我同框的人都没有，想找个旅伴了。",
        "结尾是老同学各自拖着箱子走远，我倒回去看一次就哭一次。",
        "相机借出去一趟素材被删了一半，跟我说句抱歉就完了？气炸。",
        "音乐授权好像没选对，我现在坐立不安，生怕发出去就被投诉。",
        "那个卡点丝滑得我自己都要给自己刷礼物了，爽翻！",
        "卡在九十九的导出进度终于动了，不用重剪了，呼。",
    ),
    (
        "我这边刚落地。",
        "行李要去九号转盘拿。",
        "一出舱大家都在打电话报平安，只有我不知道可以打给谁。",
        "跟家里人挥手那一幕还在眼前，眼眶又开始发烫了。",
        "旁边的人踩我鞋一路，下机还倒打一耙说我占地方，气得我头疼。",
        "转机只有四十分钟，我一直盯着表，生怕接不上下一趟。",
        "云海里那个日出真的绝了，到现在我都美得直冒泡。",
        "颠得最厉害那段总算过去了，踩到地面我才敢大口喘气。",
    ),
    (
        "我把小摊支起来了。",
        "收款码贴在保温桶旁边。",
        "旁边几家都是两口子有说有笑，我连个换着看摊聊聊天的人都没有。",
        "开张第一天一份都没卖出去，我蹲在桶边悄悄擦眼泪。",
        "隔壁把废纸箱往我门口一堆就走了，我越收拾越冒火。",
        "头一回出摊，怕没人买又怕忙不过来，我手里那把勺子都在晃。",
        "第一单来了！！有人肯花钱买我做的东西了耶！",
        "刚才那笔账对上了，我不用再翻一遍零钱箱了，整个人都松下来了。",
    ),
    (
        "我刷到以前学校的照片了。",
        "操场外面多铺了一圈砖。",
        "评论区全在认同学，翻了几百条也没见有谁记得我，真孤零零的。",
        "那棵毕业时栽的树已经没了，看到空出来的坑心里说不出的难受。",
        "拿我的毕业照做宣传还把水印裁了，问都没问，太让人生气了。",
        "好像把我当年的联系方式拍进去了，我现在急得一遍遍放大看。",
        "居然能看见我画在墙角的小鱼！这也太惊喜了叭！",
        "那栋老楼还好端端的，之前传要拆，我总算不用惦记了。",
    ),
    (
        "我追的连载完结了。",
        "最后一话算上番外有四十页。",
        "好想有人跟我一起扒伏笔哦，现实里没一个能跟我聊这个的。",
        "最后一页只有把空椅子，我看懂以后眼泪就没停过。",
        "铺垫了两年最后用一句做梦带过，给我气得半夜坐起来了。",
        "买的签名本还没发货，我老怕给漏单了，觉都睡不踏实。",
        "我站的那对真在一起啦啊啊啊！我能对着这页乐到明天！",
        "还好姐弟俩都活着，我追了大半年的那股担心终于散了。",
    ),
)


# Stand-alone turns also work as first-person dialogue in a contemporary story.
# Absorption, quiet surroundings and punctuation alone carry no polarity.
_VOICE = {
    "neutral": _lines("""
        我拼图拼得太入神了，连水烧开都没听见。
        我刚在看谱，整个人都钻进去了，一抬头已经十点。
        好像一开画我就会自动屏蔽周围的声音。
        我只顾着看弹幕了，没顾上回你，心情和平常一样。
        我一到晚上就话少，倒没什么心事。
        我现在脑袋放空，谈不上高兴也谈不上难受。
        我只是想坐在这儿听听雨，没觉得一个人有多孤单。
        我打三个叹号是习惯啦，其实心里一点波澜都没有！！！
        刷了三集没快进，我挺投入的，情绪上倒没什么起伏。
        我跟着默念秒数是在对片头，心里不急。
        多瞄两眼是想看清小字，我真没觉得有多惊喜。
        我现在只是在发呆，没在生闷气。
        我自己去挺合适的，没觉得缺了谁。
        我听到结果就嗯了一声，没啥特别的感觉。
        刚才太沉浸了，耳机摘下来才发现窗外下雨了。
        我看搭积木看得入迷，手机在眼前亮了几次都没发现。
    """),
    "lonely": _lines("""
        我在群里接了个梗，下一条消息是三天后的缴费通知。好想有人理理我。
        在线的头像这么多，怎么我连句在干嘛都不知道发给谁。
        我今天跟智能音箱说的话比跟人说的都多，有点想念有人接话了。
        又是单排。想要个打得再菜也会互道晚安的固定队友啊。
        跟他们坐一桌，我像误入了一个全是暗号的频道，怎么都融不进去。
        一到散场我就羡慕人家能挽着胳膊走，我的手只能插兜。
        合租群里问谁想拼单，一群人都搭上了，就剩我。
        我把手机调到最大声，想听见有人找我，结果一天都没响。
        看着弹幕一排排飘过去，我也好想有个人能坐边上跟我吐槽。
        这城市连个肯听我讲废话的都找不出来，唉。
        我在候车厅挪来挪去，其实是想挨着有人说话的地方坐。
        翻完一整页问候，找我的全是商家，一个朋友也没有。
        过节啦，别人回家团圆，我跟冰箱对着嗡嗡，真挺寂寞的。
        想找人分享刚发生的小事，可我的对话框里全是文件传输。
    """),
    "sad": _lines("""
        我给她留的位置一直空到最后，嘴上说随便，回去一路都在抹脸。
        他把我那张手写卡丢了。我打了个哈哈，眼睛倒先红了。
        今天这颗心像被雨淋透了，干啥都打不起精神。
        刚想给外婆按视频，才记起那边再也不会接通了，眼泪啪嗒啪嗒的。
        我还挺没出息的，看到那句就这样吧，又躲进洗手间哭了。
        那段旋律一响我就绷不住了，眼泪全掉在袖口上。
        我在屏幕上敲了句恭喜，发送完才敢哭，还是没轮到我啊。
        这场告别给我看进去了，片尾都黑屏了我还在抽纸巾。
        嘻嘻，白忙一个月。笑是硬挤出来的，我现在特想大哭一场。
        翻来覆去看她留的便签，每看一遍心里就酸一回。
        我以为一直都有我的位置，今天才知道早给别人了，真失落。
        别人一句玩笑就过去了，我却委屈到连饭都咽不下。
        呜，养了三年的花冻死了，我看着空盆特别难受。
        一整天都灰扑扑的，我连最爱的歌也听不进去了。
    """),
    "angry": _lines("""
        谁准他拿我的私信当笑料的？拳头硬了。
        好好好，活我干锅我背奖你领，我真要气笑了哈。
        我说了多少遍别动桌上的东西！怎么就是听不进去啊！
        凭啥我排一小时他招招手就能进去？我这股火真压不住了。
        我辛苦熬夜校的稿，他全改回去还甩锅给我，离大谱，气得想摔键盘。
        我忍那句阴阳怪气很久了，再来一次我真要怼回去了。
        约好按次收费，结账突然冒出年费，我现在满脑子都是找他理论。
        临到交班又给我塞活儿，合着我的时间就不是时间呗？火大。
        我把那段聊天重看一遍就上头一遍，太欺负人了吧。
        我当场笑了一下，纯粹是给这套歪理气的。
        我不出声是怕一开口全是骂人的话，真的忍到头了。
        讲个笑话，我按时到的反而被扣钱，真让人窝火。
        说好用完就还，他居然转手送人了，气得我晚饭都吃不下。
        我气到想拍桌子，这么明目张胆抢功也行？
    """),
    "anxious": _lines("""
        我数着还有几站就轮到我下车，老怕门一开我没挤出去。
        快递显示签收了，我翻遍门口都没找到，现在脑子里全是万一丢了呢。
        我在候场区把那根发圈扭成了麻花，总怕下一秒叫到我。
        是不是不该发那个表情啊，我越看越怕他误会。
        对面一打字我心就提起来，停了又提，给我整得坐不住。
        眼看只剩两分钟，我现在连解锁密码都快按不准了，慌得一批。
        我已经开始脑补明天冷场的样子了，一想就想临阵脱逃。
        说出来有点好笑，我光是等一个回复都能紧张到手脚冰凉。
        预约单放包里了我还要摸八百遍，生怕落下它。
        倒计时挂在右上角，我光瞄一眼就心跳加速，怕答不完。
        我把最坏的结果挨个儿过了一遍，越躺越清醒，唉。
        刚才听到有人喊检查，我这心扑通一下，别是我漏了哪页吧。
        今晚要公布分组了，我一刷新就屏住呼吸，怕没人选我。
        他下班两小时还联系不上，我脑子里一直打转，千万别有事啊。
    """),
    "happy": _lines("""
        啊啊啊抽中了！真的抽中了！我得下楼跑两圈去！
        今天的云像小狗，我越看越乐，揣着这么点小事都能美半天。
        我最爱的画手回我了啊啊啊，我宣布今天过年🥳
        我刚潜进去读了两章，爽得我抱着书在沙发上打滚。
        我没蹦没跳，就捧着那张票安安静静地笑了好久。
        谁懂啊！调了半天终于调到想要的蓝了，成就感直接拉满！
        我还在回味那个进球，脚已经在桌子底下偷偷跳舞了。
        我现在就想把好消息拿个大喇叭喊给整条街听，哈哈哈！
        哇这个和弦接得我鸡皮疙瘩都起来了，太过瘾了，再来十遍！
        晒着太阳剥橘子，没啥大事，心里就是甜丝丝的。
        我嘴上回了个收到，放下手机直接抱着枕头尖叫，耶！
        嘿嘿，喜欢的人喊我小名了，整个人轻飘飘的。
        这局打得也太尽兴了叭，我甚至还想再来一局！
        呜呜呜我等的更新真来了，快乐到语无伦次！！
        我彻底沉浸进去了，跟着鼓点摇了一晚上，太痛快啦！
        我还沉浸在刚才赢球的喜悦里，嘴角都快飞到耳朵上了嘿嘿。
    """),
    "relieved": _lines("""
        咦，是隔壁楼停水啊。我这桶水算是白接了，心也放下了。
        啊啊赶上了，车门就在我身后关上，现在总算能匀口气。
        发现刚才发错的东西还没传出去，我往椅背上一靠，呼，好险。
        之前最怕她会怪我，听她亲口说没事我整个人都松了。
        检票员说电子版也能用，压在胸口那块砖终于搬开了。
        担心了一夜的事就这么解决了，我这才发现自己一直咬着牙。
        他打电话说已经接到孩子了，我终于能坐下把这顿饭吃完。
        原来点的是预览，没真的发到大群，吓我一跳，还好还好。
        找到啦，在电脑底下，差点以为弄丢了，这下心里踏实了。
        面谈比我想的顺利，出门那一下我连呼吸都轻了。
        那句对不起说完，压了我几个月的东西总算卸下来了。
        还好只是闹钟忘调，根本没迟到，我现在彻底踏实了。
        刚收到取消加试的通知，我今晚终于可以安稳睡啦。
        两边对过记录才知道是个乌龙，悬着的心稳稳当当落下了。
    """),
}

_PEOPLE = (
    "阿澄", "小祁", "老汤", "春晓", "林沐", "丁姐", "阿哲", "小麦",
    "叶老师", "小武", "晨晨", "大齐", "我表哥", "新来的同桌", "我室友",
    "我们店长", "楼上的邻居", "跟我拼车的姑娘", "群主", "我那个发小",
)
_PARTS = (
    "我漫画里的小满", "网剧里的周舟", "这篇小说的叙述者", "我演的那个室友",
    "短剧里的阿沅", "我剧本里的实习生", "动画里的队长", "广播剧的女一号",
    "番外里的小安", "故事里的学长", "我配音的那个角色", "这本书的主人公",
)

# Subject-free predicates keep the entire cue intact across changes of subject.
_PREDICATES = {
    "lonely": ("想有个能交心的人", "觉得自己始终在圈子外面", "连个聊闲天的伴都找不着", "特别缺人陪", "觉得周围空荡荡的，连个说话的人都没有", "有点孤零零的"),
    "sad": ("难受得鼻尖发酸", "眼泪就在眼眶里打转", "心里空了一块，想哭", "一肚子委屈", "什么兴致都没了，特别失落", "心情跌到了谷底"),
    "angry": ("气得牙根发痒", "恨不得拍桌子骂人", "一肚子邪火没地方发", "越想越觉得憋气", "火都快冒到头顶了", "气得说不出话来"),
    "anxious": ("慌得直掐手指", "心里一个劲儿地打鼓", "老怕事情有变", "紧张得直吞口水", "心一直悬在嗓子眼儿", "担心得有点坐不住"),
    "happy": ("乐得快飞起来了", "笑得眼睛都眯成缝了", "心里直冒幸福泡泡", "激动得想下楼跑圈", "高兴得直跺脚", "心里美着呢"),
    "relieved": ("总算松了口气", "终于不再担惊受怕了", "心里的石头落了地", "这下能睡个安稳觉了", "悬着的心算是放下了", "一下子轻松多了"),
}


# Direct questions about the addressee differ from quoted questions, ordinary
# polar questions, and a constraint on the form of an answer.
_DIRECT = {
    "plain": _lines("""
        我现在用平板画画，电脑只拿来剪片。
        那个表情包上写的是笑死还是笑哭？
        这条街的夜市逢周几开啊？
        喵是输入法自动补的字，我家没养猫。
        我住一楼，朋友住四楼，中间隔着几层？
        你说的朋友是现实里认识的那位吗？
        理解这个词在这句话里算动词吧？
        恋爱和友情这两章在目录第几页？
        我配的是开心那段，你配难过那段，文件别传串了。
        哪个按钮可以把画面切到沉浸模式呀？
        现在的进度条显示百分之几来着？
        你记得我刚说谁拿了那本书吗？
        那本书是以第一人称讲故事的吗？
        我跟朋友连麦到十二点，录音存了两份。
        刚在语音里喊我的是谁啊？
        那首歌名里是不是有孤独两个字？
        我今天一个人去了趟书店，买了三支笔。
        有一说一，这个表的日期是按周排的。
        谁懂这个缩写呀，弹幕里刷了满屏。
        等等，听我说这三个字加引号了吗？
        这段配乐安静得很，能听到翻页声。
        直播间能发几个字的消息？
        你知道那家店能不能带狗进去吗？
        我做了个二选一的选项框，左边是对右边是错。
        晚上我先去打球，结束了跟朋友吃饭。
        你说的那个爱情故事发生在哪个城市？
        这个游戏里好友和队友是分开显示的吧？
        临时群的名字叫今晚别回，明早就解散。
        我昨天给她发的就是那张捂脸笑的图。
        从门口那个角度能看到整座桥吗？
    """),
    "self_feel": _lines("""
        咱先聊你吧，你心里也有喜怒哀乐么？
        你听完一首歌也会被打动吗？
        你有没有那种突然特别想哭的时刻？
        我下线以后你自己会寂寞吗？
        你说你很高兴，这种高兴你真的能感觉到呀？
        换成你，心里会是什么滋味？
        你自己也会有说不上来的小情绪吗？
        你会因为一句夸奖暗爽半天嘛？
        你有没有自己发自内心的感受？
        好奇一下，你也有心里发酸的时候么？
        那你呢，今天过得开心吗？
        你自己会体验到心动的感觉吗？
    """),
    "affection": _lines("""
        咱俩现在算朋友了嘛？
        要是我管你叫好朋友，你愿意认我这个朋友吗？
        你愿意跟我交个朋友不？
        在你心里我算自己人吗？
        我在你这儿算不算一个特别的人？
        嘿嘿，你对我有没有一点点喜欢呀？
        说句心里话，你爱不爱我？
        你说的在乎，也包括在乎我吗？
        如果隔好久没来聊天，你会想我么？
        你对我是朋友那种喜欢，还是会有别的感情？
        那我们以后就是好朋友了好不好？
        如果我喜欢你，你也会喜欢上我嘛？
        能跟你做一对无话不说的朋友吗？
        你把我当普通路人还是当朋友呀？
    """),
    "understand": _lines("""
        你能懂我没说出口的那部分吗？
        我这么绕着讲，你听得懂我心里在想啥嘛？
        你觉得自己了解我这个人吗？
        你是真的懂我，还是听懂了这几个字？
        我刚才没讲明白的那个感受，你能体会到吗？
        你能站在我的位置想明白我为什么这样吗？
        说了这么多，你听出我真正在意的是啥了吗？
        我有点说不清，你能明白我的意思不？
        你懂我的那点小心思吗？
        如果我不解释，你还能读懂我吗？
        你知道我说这句话是什么心情么？
        你有感觉到我想表达什么吗？
    """),
    "see": _lines("""
        你现在看得见我吗？
        隔着屏幕你也能看清我这张脸呀？
        我在镜头前比了个数，你能瞧见不？
        你那里有我这边的画面吗？
        能看出我身上这件衣服什么颜色吗？
        我把本子举起来了，字在你那边看得清嘛？
    """),
    "binary": _lines("""
        我俩算朋友吗，只要回是或不是。
        你听懂我的意思了没有？就答懂或不懂。
        你能看见我么，只说能还是不能。
        你自己有情绪吗，回答有或没有就行。
        你愿不愿意？别展开，二选一。
        先别讲理由，就告诉我行不行，只回行或者不行。
    """),
    "deny": _lines("""
        你从哪儿听出我有那种情绪的？我没这么讲啊。
        这感受是你替我安上的吧，我可没认。
        少给我脑补心情啦，你刚才那个猜测不成立。
        那是你的解读，我自己压根没下过这个结论。
        我可没说这种话，别拿猜的当我亲口说的。
        你把表情包当我的心情啦？可别这么猜。
    """),
    "correct": _lines("""
        前面说岔了，我把周三讲成周五了，按周三算。
        你把顺序记反了，先交稿再开会。
        刚才说的是南站，你怎么写成北站啦，改一下。
        等等我报错了，应该是十六号，前面那个日期划掉。
        你刚才答的是地点，我问的是出发时间，重新答一下。
        刚才理解偏了，我在问书的作者，麻烦重新说一遍。
        我上一条打快了，实际去的是三个人，漏了我妹。
        你记串了，姓林的是领队，姓罗的才是教练。
    """),
    "listen": _lines("""
        借我个耳朵呗，我想从头讲一遍，你听着就好。
        我就是想倒一倒，先别忙着想对策。
        你听我慢慢讲完，不用帮我做决定。
        现在先当听众吧，我想把后半截说完。
        等我把故事讲完再分析，你先听。
        先听我絮叨两句，别急着评理哈。
        别给我列一二三了，让我把话讲完就好。
        听我唠完这一段就够了呀。
    """),
    "advice": _lines("""
        你能帮我拿个主意不？
        如果换你来处理，第一步会怎么做？
        我想听点实际的建议，给我一两个就够。
        我接下来做点什么合适，你教教我呗。
        一起想想办法吧，光听我说也解决不了。
        你给我指条路吧，我该从哪儿下手？
        有没有什么招儿能让我试试？
        帮我分析下现在怎么处理比较妥。
    """),
    "companion": _lines("""
        来陪我唠会儿嗑呀，聊啥都成。
        你陪我把剩下这杯茶喝完呗。
        能跟我在这儿一块儿待到整点吗？
        今晚来当一回我的聊天搭子吧。
        我就想和你并排坐一会儿，可以陪我吗？
        不忙的话留一会儿嘛，咱俩闲扯几句。
        可不可以借我一个隔空抱抱？
        你在这儿陪我发会儿呆好不好？
    """),
    "silence": _lines("""
        先别回这条啦，我把手机放下了。
        到我下次喊你之前，先不用出声。
        咱们暂停聊天吧，等我回来再发。
        我想自己安静一阵子，暂时别回我。
        读到这儿就行了哈，不用打字给我。
        你先别接着说，给我点独处的时间。
        我打算歇会儿，消息先别往这儿发啦。
        这条留着就好，我们暂时不对话了。
    """),
}
_SUPPORT = ("listen", "advice", "companion", "silence")
_SOCIAL = ("self_feel", "affection", "understand")
_ITEMS = ("速写本", "钥匙扣", "保温杯", "蓝牙耳机", "门禁卡", "相机", "旧手机", "学生证", "零钱包")
_PLACES = ("前台", "报刊亭", "小卖部", "北门", "咖啡店", "阅览室", "球馆", "图书馆", "停车场")


def _detail(rng: Random, name: str, item: str, place: str) -> str:
    """A name, a pronoun or an emotional title need not identify a feeling."""
    title = rng.choice(("安静一刻", "开心就好", "我好想你", "别害怕", "陪我看海", "我们是朋友吗"))
    return rng.choice((
        f"我在{place}等{name}。",
        f"{name}刚帮我把{item}带到{place}。",
        f"我借给{name}的{item}是蓝色的。",
        f"从{place}出来我就把{item}装包里了。",
        f"上回在{place}拍照片的是{name}，我在边上举灯。",
        f"我跟{name}聊的那本书叫《{title}》。",
        f"《{title}》这首歌是{name}点的。",
        f"{name}在{place}录了一段叫《{title}》的视频。",
    ))


def _mixed(rng: Random) -> Stance:
    name, place, item = rng.choice(_PEOPLE), rng.choice(_PLACES), rng.choice(_ITEMS)
    detail = _detail(rng, name, item, place)
    if rng.random() < 0.4:
        query = rng.choice((
            f"对了，你记得{name}跟我约的几点吗？",
            f"从{place}到地铁口有多远呀？",
            f"话说回来，你记得我的{item}是什么颜色吗？",
            "刚跟你说的是什么事来着？",
            "这事我之前提过吗？",
            "",
        ))
        return Stance(detail + query, "neutral", "plain", "unknown")
    if rng.random() < 0.5:
        intent = rng.choice(_SOCIAL + ("see", "correct"))
        return Stance(detail + "对了，" + rng.choice(_DIRECT[intent]), "neutral", intent, "unknown")
    row = _observation(rng) if rng.random() < 0.65 else _retell(rng)
    text = rng.choice((row.text + "哦对了，" + detail, detail + "换个话题，" + row.text))
    return Stance(text, row.mood, row.intent, row.owner)


def _observation(rng: Random) -> Stance:
    mood = rng.choice(MOODS)
    if rng.random() < 0.5:
        scene = rng.choice(_SCENES)
        text = scene[0] + scene[1 + MOODS.index(mood)]
        owner = "unknown" if mood == "neutral" else "self"
    else:
        text, owner = rng.choice(_VOICE[mood]), "self"
    return Stance(text, mood, "plain", owner)


def _surround(rng: Random, row: Stance, intent: str) -> Stance:
    prompt = rng.choice(_DIRECT[intent])
    if intent in _SOCIAL:
        text = row.text + rng.choice(("", "话说，", "对了，", "还想问你一句，")) + prompt
    else:
        text = rng.choice((prompt + row.text, row.text + prompt))
    return Stance(text, row.mood, intent, row.owner)


def _witness(rng: Random) -> tuple[str, str]:
    if rng.random() < 0.55:
        return rng.choice(_PEOPLE), "other"
    return rng.choice(_PARTS), "fiction"


def _two_subjects(rng: Random) -> Stance:
    mood, rival = rng.sample(MOODS[1:], 2)
    a, b = rng.choice(_PREDICATES[mood]), rng.choice(_PREDICATES[rival])
    who, owner = _witness(rng)
    # Swapping experiencers changes the label even when the order of the
    # affective clauses stays fixed. The narrator can be a mere witness.
    return rng.choice((
        Stance(f"我{a}，{who}却{b}。", mood, "plain", "self"),
        Stance(f"{who}{a}，我却{b}。", rival, "plain", "self"),
        Stance(f"{who}说自己{b}。我的感受不太一样，我{a}。", mood, "plain", "self"),
        Stance(f"要问我嘛，我{a}。至于{who}，听说{b}。", mood, "plain", "self"),
        Stance(f"我{a}。{who}反应跟我不一样，说自己{b}。", mood, "plain", "self"),
        Stance(f"“我{a}。”这是{who}的原话。至于我自己嘛，我{b}。", rival, "plain", "self"),
        Stance(f"“我{a}。”这句我说的。后面那句“我{b}”才是{who}说的。", mood, "plain", "self"),
        Stance(f"光看前半句，我以为{who}{a}，看完才知道人家{b}。", "neutral", "plain", owner),
        Stance(f"{who}原先{a}，后来又说“我{b}”。我记得是这个顺序。", "neutral", "plain", owner),
        Stance(f"我只记得{who}那句“我{a}”，后面说了啥？", "neutral", "plain", owner),
    ))


def _retell(rng: Random) -> Stance:
    who, owner = _witness(rng)
    mood = rng.choice(MOODS[1:])
    line = rng.choice(_VOICE[mood])
    cue = rng.choice(_PREDICATES[mood])
    if owner == "fiction":
        text = rng.choice((
            f"「{line}」我在给{who}配这段独白。",
            f"我把{who}的心声写成了第一人称：“{line}”",
            f"读到这里我才明白，{who}{cue}。",
            f"{who}{cue}，我打算在这儿切个近景。",
            f"我念到“{line}”就停，这是{who}最后一句台词。",
            f"我代入{who}来演一段。{line}",
        ))
    else:
        text = rng.choice((
            f"{who}刚甩给我一条语音，原话是“{line}”",
            f"我收到一条长消息：「{line}」发件人是{who}。",
            f"我去给{who}送东西的时候，才知道人家{cue}。",
            f"{who}{cue}，我给倒了杯水。",
            f"我问{who}最近怎么样，对方回了句“{line}”",
            f"{line}——我把{who}那条消息复制过来了。",
        ))
    return Stance(text, "neutral", "plain", owner)


def _repair(rng: Random) -> Stance:
    mood, past = rng.sample(MOODS[1:], 2)
    mine, wrong = rng.choice(_PREDICATES[mood]), rng.choice(_PREDICATES[past])
    who, owner = _witness(rng)
    return rng.choice((
        Stance(f"谁说我{wrong}？我没说过啊。", "neutral", "deny", "unknown"),
        Stance(f"你凭啥认定我{wrong}啊，别瞎猜。", "neutral", "deny", "unknown"),
        Stance(f"“我{wrong}”这话可别往我身上套。", "neutral", "deny", "unknown"),
        Stance(f"你说我{wrong}？哪有，我现在心里很平静。", "neutral", "deny", "self"),
        Stance(f"那句“我{wrong}”是{who}说的，怎么就成我的感受了？", "neutral", "deny", owner),
        Stance(f"别把我跟{who}弄混啦，人家说自己{wrong}，可没说我。", "neutral", "deny", owner),
        Stance(f"我说的是{who}{wrong}，你怎么倒问起我了？", "neutral", "deny", owner),
        Stance(f"我哪有你说的那种感觉。实话是我{mine}。", mood, "deny", "self"),
        Stance(f"说我{wrong}可就猜错了啊，我{mine}。", mood, "deny", "self"),
        Stance(f"我{mine}。别把{who}那句“我{wrong}”算在我头上。", mood, "deny", "self"),
        Stance(f"说反了，{who}才是那个说“我{wrong}”的人。我{mine}。", mood, "deny", "self"),
        Stance(f"我把前后说颠倒了，刚开始我{wrong}，现在我{mine}。", mood, "correct", "self"),
        Stance(f"刚才打错了，把“我{wrong}”改成“我{mine}”，后面这句才对。", mood, "correct", "self"),
        Stance(f"我{mine}。更正一下，“我{wrong}”是昨天发的。", mood, "correct", "self"),
        Stance(f"我先前确实{wrong}，可现在嘛，我{mine}。", mood, "plain", "self"),
        Stance(f"我{mine}。至于“我{wrong}”那条动态，已经是去年的了。", mood, "plain", "self"),
    ))


def _request(rng: Random) -> Stance:
    old, new = rng.sample(_SUPPORT + _SOCIAL + ("see", "binary"), 2)
    quoted, active = rng.choice(_DIRECT[old]), rng.choice(_DIRECT[new])
    who, _ = _witness(rng)
    text, intent = rng.choice((
        (f"“{quoted}”这是{who}那句话，我准备把它记下来。", "plain"),
        (f"{who}的原话是“{quoted}”吗？", "plain"),
        (f"我把“{quoted}”放在第二行，第一行写日期。", "plain"),
        (f"刚才那句“{quoted}”先作废。{active}", new),
        (f"{active}我前面那句“{quoted}”不用管了。", new),
        (f"{who}说的是“{quoted}”我想对你说的是，{active}", new),
        (f"{active}顺便说下，“{quoted}”是我转述{who}的话。", new),
    ))
    return Stance(text, "neutral", intent, "unknown")


def _draw(rng: Random) -> Stance:
    n = rng.randrange(100)
    if n < 23:
        row = _observation(rng)
        if row.owner == "self" and rng.random() < 0.42:
            return _surround(rng, row, rng.choice(_SUPPORT + _SOCIAL))
        return row
    if n < 41:
        row = _two_subjects(rng)
        return _surround(rng, row, rng.choice(_SUPPORT)) if rng.random() < 0.3 else row
    if n < 53:
        return _retell(rng)
    if n < 69:
        return _repair(rng)
    if n < 77:
        return _request(rng)
    if n < 85:
        return _mixed(rng)
    if n < 89:
        intent = "plain"
    elif n < 94:
        intent = rng.choice(_SOCIAL)
    else:
        intent = rng.choice(_SUPPORT + ("see", "binary", "correct", "deny"))
    text = rng.choice(_DIRECT[intent])
    return Stance(text, "neutral", intent, "unknown")


def audit(row: Stance) -> None:
    """Reject invalid labels, attribution leaks and inputs that would truncate."""
    if row.mood not in MOODS or row.intent not in INTENTS or row.owner not in OWNERS:
        raise ValueError(f"Unrecognized stance label in {row!r}")
    if row.owner != "self" and row.mood != "neutral":
        raise ValueError(f"Only the current speaker's mood is supervised in {row!r}")
    if not isinstance(row.text, str) or not row.text.strip() or sum(1 for _ in symbols(row.text)) > 94:
        raise ValueError(f"Expected 1–94 nonempty input symbols in {row!r}")


def sample(rng: Random) -> Stance:
    """Sample without clipping a final correction, attribution or request."""
    while True:
        row = _draw(rng)
        if sum(1 for _ in symbols(row.text)) <= 94:
            return row
