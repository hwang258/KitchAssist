"""Offline checks for the finite simulation instruction grammar."""
import unittest

if __package__:
    from .intent import parse
else:
    from intent import parse


class IntentTest(unittest.TestCase):
    def assert_cases(self, task, action, *commands):
        for command in commands:
            with self.subTest(command=command):
                self.assertEqual(parse(command), dict(text=command, task=task, action=action))

    def reject(self, *commands):
        for command in commands:
            with self.subTest(command=command):
                with self.assertRaisesRegex(ValueError, r"[\u4e00-\u9fff]"):
                    parse(command)

    def test_fridge(self):
        self.assert_cases("fridge", "open", "打开冰箱", "请打开冰箱左门", "请帮我把冰箱门拉开。",
                          "  冰箱门 开一下！", "麻烦把冰箱的左侧门打开", "打开左边的冰箱门",
                          "Open the fridge.", "Please open the left refrigerator door!",
                          "Could you please open the left door of the fridge?")
        self.assert_cases("fridge", "close", "冰箱门关一下", "请关闭冰箱的门", "把冰箱门关好",
                          "合上冰箱左门", "Close the refrigerator", "Shut the fridge door")
        self.assert_cases("fridge", "cycle", "请把冰箱门打开再关上", "先打开冰箱门，然后关上它。",
                          "请先打开冰箱再把它关上", "冰箱门先拉开再合上", "先开后关冰箱门",
                          "打开冰箱，再关闭冰箱", "Open and close the fridge door",
                          "Open the fridge, then close it.", "Open the fridge and shut the door")

    def test_faucet(self):
        self.assert_cases("faucet", "open", "帮我拧开水龙头", "打开水龙头", "水龙头打开一下",
                          "请把水槽上的水龙头打开", "Turn on the faucet.", "Turn the tap on",
                          "Can you turn on the kitchen faucet?", "open the tap")
        self.assert_cases("faucet", "close", "关闭水龙头", "请把水龙头关掉", "关上水龙头",
                          "turn the faucet off", "Switch off the tap!", "close the faucet")
        self.assert_cases("faucet", "cycle", "帮我打开水龙头再关掉", "把水龙头拧开，然后再关上",
                          "水龙头先开后关", "打开水龙头再把它关掉", "Turn on the tap, then turn it off",
                          "switch the faucet on and off", "Turn on and off the faucet")

    def test_cup(self):
        self.assert_cases("cup", "pick", "把杯子拿起来再放回去", "请夹起水杯", "抓取杯子", "抓杯子", "拿一下杯子",
                          "请把桌上的杯子拿起来，再放回原位。", "麻烦帮我把这个杯子拿起来，谢谢！",
                          "拿起杯子，再把它放回原处", "Pick up the cup", "Lift the mug, please!",
                          "Pick the cup up, then put it back.", "Grab a cup and put it down",
                          "Ｐｉｃｋ ｕｐ ｔｈｅ ｃｕｐ！")

    def test_explicit_negative(self):
        self.reject("不要打开冰箱门", "别关水龙头", "不准动杯子", "请不要把杯子拿起来",
                    "停止打开水龙头", "取消，打开冰箱", "不要先开再关冰箱门",
                    "DO NOT OPEN THE FRIDGE", "Don't turn on the tap", "Don’t grasp the cup",
                    "never pick up the mug", "open the fridge without closing it")

    def test_no_compound_or_ambiguous_request(self):
        self.reject("先关冰箱再打开", "把冰箱门关上再拉开", "开关冰箱门", "开关水龙头", "水龙头开关", "冰箱开关",
                    "打开或关闭冰箱", "把水龙头打开，打开水龙头", "开冰箱再关水龙头",
                    "拿起杯子并打开冰箱", "pick up the cup and turn the faucet on",
                    "open or close the fridge", "turn the tap off and then on", "open the fridge twice",
                    "打开冰箱和抽屉", "帮我打开冰箱，拿出鸡蛋", "打开冰箱门还是关门",
                    "打开冰箱右门", "打开左右冰箱门", "open the right fridge door",
                    "close both fridge doors", "open the right-hand door of the fridge")

    def test_other_requests(self):
        self.reject(None, 1, "", "   ", "开门", "杯子", "冰箱", "水龙头", "把它关上", "关掉冰箱电源",
                    "把杯子放进水池", "把杯子放在桌上", "请拿两个杯子", "拿起杯子放进冰箱",
                    "打开柜门", "打开冰箱冷冻室", "run fridge", "pour water into the cup",
                    "close it", "turn on the stove", "pick up the blue cup", "pick up the cups",
                    "pick up the cup and put it in the sink", "打开冰箱; rm -rf /", "x"*181)


if __name__ == "__main__":
    unittest.main()
