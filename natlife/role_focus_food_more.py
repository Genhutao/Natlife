"""Additional ordinary food vocabulary for role-scene generalization.

The original curriculum stays unchanged. New scenes synthesize synthetic role
sentences, never chat records, with food and non-food alternatives.
"""
from . import role_focus_frame_data as base

EXTRA_TEXT = (
    "锅贴 煎饺 蒸饺 小笼包 灌汤包 生煎 锅盔 肉夹馍 菜夹馍 春卷 炸糕 麻花 糖油饼 "
    "粽子 汤圆 元宵 炒饭 蛋炒饭 煲仔饭 盖浇饭 卤肉饭 肠粉 叉烧包 虾饺 云吞 馄饨 "
    "刀削面 拉面 米线 河粉 凉皮 凉粉 豆花 双皮奶 冰粉 酸辣粉 螺蛳粉 热干面 "
    "麻辣烫 串串 关东煮 煎饼 煎饼果子 鸡蛋灌饼 烤冷面 铜锣烧 鲷鱼烧 泡芙 蛋挞 "
    "牛轧糖 雪花酥 驴打滚 绿豆糕 桂花糖 糖藕 炸串 鸡米花 薯饼 饭卷 寿司 便当 "
    "奶昔 豆奶 椰汁 玉米汁 黑芝麻糊 肉燕 鱼丸 虾滑 羊肉串 烤肠 煎蛋 卤蛋 茶叶蛋 "
    "豆腐脑 豆浆 米糊 烤玉米 玉米棒 煎饼盒子 葱油饼 手抓饼 鸡蛋饼 酥饼 桃酥 芝麻球"
)
EXTRA = tuple(dict.fromkeys(EXTRA_TEXT.split()))


def scene(r):
    """Temporarily expose extra foods to the frozen upstream generator."""
    original = base.MEALS
    try:
        if r.random() < 0.60:
            base.MEALS = tuple(dict.fromkeys((*original, *EXTRA)))
        return base.scene(r)
    finally:
        base.MEALS = original


def request(r):
    return base.request(r)


def held():
    """Unseen foods whose characters partly recur in food names above."""
    return (
        "卤煮", "炒肝", "面茶", "糖耳朵", "糊塌子", "褡裢火烧", "拨鱼儿", "抿尖",
        "猫耳朵", "碗托", "莜面鱼鱼", "洋芋擦擦", "鸡丝凉面", "酿皮", "米豆腐", "叶儿粑",
    )
