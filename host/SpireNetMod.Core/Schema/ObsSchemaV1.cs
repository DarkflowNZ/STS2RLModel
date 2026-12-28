using System.Collections.Generic;

namespace SpireNetMod.Core.Schema;

public static class ObsSchemaV1
{
    public const int SchemaVersion = 1;
    public const int FrameMagic = 0x424F5053;
    public const int HeaderLen = 16;
    public const int GlobalLen = 64;
    public const int NTables = 16;
    public const int DirStride = 5;
    public const int WordBytes = 4;
    public const int GlobalOffset = HeaderLen * WordBytes;
    public const int DirOffset = GlobalOffset + GlobalLen * WordBytes;
    public const int DataOffset = DirOffset + NTables * DirStride * WordBytes;

    public const int ForecastTable = 16;
    public const int ForecastNCols = 17;
    public const int ForecastMaxRows = 256;

    public const int TurnTable = 17;
    public const int FoeTable = 18;
    public const int RouteTable = 19;
    public const int TurnNCols = 11;
    public const int FoeNCols = 5;
    public const int RouteNCols = 12;
    public const int TurnMaxRows = 4;
    public const int FoeMaxRows = 32;
    public const int RouteMaxRows = 96;

    public const int HDrawTable = 20;
    public const int HDrawNCols = 3;

    public const int StructRefTable = 20;
    public const int StructRefNCols = 7;
    public const int StructRefMaxRows = 128;

    public const int PubRunTable = 21;
    public const int PubCardMetaTable = 22;
    public const int PubFoePassiveTable = 23;
    public const int PubCardRowExtraTable = 24;
    public const int PubMapNodeOddsTable = 25;
    public const int PubParentMenuTable = 26;

    public const int PubRunNCols = 12;
    public const int PubCardMetaNCols = 13;
    public const int PubFoePassiveNCols = 5;
    public const int PubCardRowExtraNCols = 6;
    public const int PubMapNodeOddsNCols = 7;
    public const int PubParentMenuNCols = 8;

    public static readonly int[] PubV2Tables =
    {
        PubRunTable,
        PubCardMetaTable,
        PubFoePassiveTable,
        PubCardRowExtraTable,
        PubMapNodeOddsTable,
        PubParentMenuTable,
    };

    public static readonly int[] PubV2NCols =
    {
        PubRunNCols,
        PubCardMetaNCols,
        PubFoePassiveNCols,
        PubCardRowExtraNCols,
        PubMapNodeOddsNCols,
        PubParentMenuNCols,
    };

    public static readonly int[] PubV2MaxRows =
    {
        1, 128, 32, 128, 96, 64,
    };

    public static readonly int[] NCols =
    {
        32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7,
    };

    public static readonly int[] MaxRows =
    {
        4, 1024, 4096, 32, 256, 64, 160, 48, 40, 16, 96, 192, 256, 256, 121, 1024,
    };

    public const string CardChoiceAuxVocab = "enum:PileType";
    public const string CrystalActionAuxVocab = "enum:CrystalSphereToolType";

    public static readonly IReadOnlyDictionary<int, string> CreatureModelVocab = new Dictionary<int, string>
    {
        [(int)CreatureKind.Player] = "character",
        [(int)CreatureKind.Pet] = "monster",
        [(int)CreatureKind.Enemy] = "monster",
    };

    public static readonly IReadOnlyDictionary<int, string> OptionKeyVocab = new Dictionary<int, string>
    {
        [(int)OptionKind.EventOption] = "event_option_key",
        [(int)OptionKind.RestOption] = "rest_option",
        [(int)OptionKind.RewardItem] = "enum:RewardType",
        [(int)OptionKind.ShopEntry] = "shop_section",
        [(int)OptionKind.CardRewardAlt] = "card_reward_alt",
        [(int)OptionKind.ConfirmChoice] = "confirm_key",
    };

    public static readonly IReadOnlyDictionary<int, string> RefCategoryVocab = new Dictionary<int, string>
    {
        [(int)RefCategory.Card] = "card",
        [(int)RefCategory.Relic] = "relic",
        [(int)RefCategory.Potion] = "potion",
        [(int)RefCategory.Power] = "power",
        [(int)RefCategory.Enchantment] = "enchantment",
        [(int)RefCategory.Affliction] = "affliction",
        [(int)RefCategory.Orb] = "orb",
        [(int)RefCategory.Monster] = "monster",
        [(int)RefCategory.Event] = "event",
    };

    public static readonly string[] VocabCategories =
    {
        "card", "relic", "potion", "power", "monster", "encounter", "event", "enchantment",
        "affliction", "orb", "act", "character", "modifier", "card_pool", "relic_pool", "potion_pool",
        "enum:CardType", "enum:CardRarity", "enum:TargetType", "enum:CardKeyword", "enum:CardTag",
        "enum:CardCostColor", "enum:PileType", "enum:UnplayableReason", "enum:OrbEvokeType",
        "enum:CardMultiplayerConstraint", "enum:IntentType", "enum:PowerType", "enum:PowerStackType",
        "enum:PowerInstanceType", "enum:RelicRarity", "enum:RelicStatus", "enum:PotionRarity",
        "enum:PotionUsage", "enum:EnchantmentStatus", "enum:HpDisplay", "enum:CombatSide",
        "enum:PlayerTurnPhase", "enum:MapPointType", "enum:MapPointState", "enum:RoomType",
        "enum:RewardType", "enum:GameMode", "enum:AscensionLevel", "enum:ArrowStatus",
        "enum:CrystalSphereItemType", "enum:CrystalSphereToolType", "enum:StaticHoverTip",
        "var_name", "event_option_key", "event_page", "rest_option", "card_reward_alt",
        "prompt_key", "confirm_key", "slot_name", "shop_section",
    };
}

public static class H
{
    public const int Magic = 0;
    public const int SchemaVersion = 1;
    public const int MsgType = 2;
    public const int VocabHash = 3;
    public const int CatalogHash = 4;
    public const int EpisodeId = 5;
    public const int StepId = 6;
    public const int FrameBytes = 7;
    public const int NTables = 8;
    public const int GlobalLen = 9;
    public const int Flags = 10;
    public const int Result = 11;
    public const int NActions = 12;
    public const int AutoSteps = 13;
    public const int HostUs = 14;
    public const int Reserved = 15;
}

public static class G
{
    public const int Kind = 0;
    public const int KindSub = 1;
    public const int NSeats = 2;
    public const int ViewMode = 3;
    public const int ViewSeat = 4;
    public const int ActingSeat = 5;
    public const int Ascension = 6;
    public const int GameMode = 7;
    public const int ActIndex = 8;
    public const int ActId = 9;
    public const int ActFloor = 10;
    public const int TotalFloor = 11;
    public const int MapRows = 12;
    public const int CurRow = 13;
    public const int CurCol = 14;
    public const int RoomType = 15;
    public const int BossEncounter = 16;
    public const int SecondBossEncounter = 17;
    public const int AncientEvent = 18;
    public const int InCombat = 19;
    public const int CombatRound = 20;
    public const int CombatSide = 21;
    public const int PlayerPhase = 22;
    public const int Reserved23 = 23;
    public const int PromptKey = 24;
    public const int PromptSourceCat = 25;
    public const int PromptSourceId = 26;
    public const int SelMin = 27;
    public const int SelMax = 28;
    public const int SelCount = 29;
    public const int SelFlags = 30;
    public const int EventId = 31;
    public const int EventPageKey = 32;
    public const int EventFlags = 33;
    public const int RestFlags = 34;
    public const int RewardFlags = 35;
    public const int ShopFlags = 36;
    public const int TreasurePhase = 37;
    public const int CardRewardFlags = 38;
    public const int BundleFlags = 39;
    public const int ConfirmKey = 40;
    public const int CrystalDivinations = 41;
    public const int CrystalTool = 42;
    public const int PlayersAlive = 43;
    public const int CombatsWon = 44;
    public const int ElitesWon = 45;
    public const int BossesWon = 46;
    public const int LastWonRoomType = 47;
    public const int LastWonTotalFloor = 48;
    public const int TerminalReason = 49;
    public const int AbortReason = 50;
    public const int PolicyDecisions = 51;
    public const int SeatScreen0 = 52;
    public const int SeatStatus0 = 56;
    public const int SelEnchantId = 60;
}

public enum MsgType
{
    Obs = 1,
    Terminal = 2,
    Error = 3,
}

public enum Kind
{
    None = 0,
    Map = 1,
    Combat = 2,
    CardSelect = 3,
    Reward = 4,
    CardReward = 5,
    Event = 6,
    Shop = 7,
    Rest = 8,
    Treasure = 9,
    Confirm = 10,
    Bundle = 11,
    Crystal = 12,
    Terminal = 13,
}

public enum CardSelectSub
{
    SimpleGrid = 1,
    SimpleGridRewards = 2,
    CombatPile = 3,
    Hand = 4,
    HandDiscard = 5,
    HandUpgrade = 6,
    DeckUpgrade = 7,
    DeckTransform = 8,
    DeckEnchant = 9,
    DeckRemoval = 10,
    DeckGeneric = 11,
    ChooseACard = 12,
}

public enum Zone
{
    None = 0,
    Hand = 1,
    Draw = 2,
    Discard = 3,
    Exhaust = 4,
    Play = 5,
    Deck = 6,
    Choice = 7,
    Offer = 8,
    Preview = 9,
}

public enum CreatureKind
{
    Player = 1,
    Pet = 2,
    Enemy = 3,
}

public enum OptionKind
{
    EventOption = 1,
    RestOption = 2,
    RewardItem = 3,
    ShopEntry = 4,
    CardRewardAlt = 5,
    TreasureRelic = 6,
    Bundle = 7,
    ConfirmChoice = 8,
}

public enum Verb
{
    Invalid = 0,
    EndTurn = 1,
    UndoEndTurn = 2,
    PlayCard = 3,
    UsePotion = 4,
    DiscardPotion = 5,
    Travel = 6,
    SelectCard = 7,
    ConfirmSelection = 8,
    Cancel = 9,
    Skip = 10,
    ChooseOption = 11,
    PickOfferCard = 12,
    Proceed = 13,
    OpenChest = 14,
    CrystalClick = 15,
}

public enum RefCategory
{
    Unknown = 0,
    Card = 1,
    Relic = 2,
    Potion = 3,
    Power = 4,
    Enchantment = 5,
    Affliction = 6,
    Orb = 7,
    Monster = 8,
    Event = 9,
}

public enum FrameFlag
{
    Terminal = 1 << 0,
    Overflow = 1 << 1,
    Elided = 1 << 2,
    HasMap = 1 << 3,
    DeckInCombat = 1 << 4,
    TeamView = 1 << 5,
    UpgradePreview = 1 << 6,
    TargetPreview = 1 << 7,
}

public enum MapNodeFlag
{
    Quest = 1 << 0,
    Boss = 1 << 1,
    SecondBoss = 1 << 2,
    Start = 1 << 3,
    VoteSeat0 = 1 << 4,
    VoteSeat1 = 1 << 5,
    VoteSeat2 = 1 << 6,
    VoteSeat3 = 1 << 7,
}

public enum PotionFlag
{
    Usable = 1 << 0,
    Discardable = 1 << 1,
    Queued = 1 << 2,
}

public enum TableId
{
    Seats = 0,
    Cards = 1,
    Vars = 2,
    Creatures = 3,
    Powers = 4,
    Intents = 5,
    Relics = 6,
    Potions = 7,
    Orbs = 8,
    Arrows = 9,
    MapNodes = 10,
    MapEdges = 11,
    Options = 12,
    Refs = 13,
    Cells = 14,
    Actions = 15,
}

public static class SeatCol
{
    public const int Seat = 0;
    public const int CharacterId = 1;
    public const int CreatureRow = 2;
    public const int PrivateVisible = 3;
    public const int Alive = 4;
    public const int Hp = 5;
    public const int MaxHp = 6;
    public const int Block = 7;
    public const int Gold = 8;
    public const int PotionSlots = 9;
    public const int Energy = 10;
    public const int MaxEnergy = 11;
    public const int Stars = 12;
    public const int OrbCapacity = 13;
    public const int HandCount = 14;
    public const int DrawCount = 15;
    public const int DiscardCount = 16;
    public const int ExhaustCount = 17;
    public const int DeckCount = 18;
    public const int ReadyToEndTurn = 19;
    public const int TurnNumber = 20;
    public const int ArrowSlots = 21;
    public const int ArrowsAvailable = 22;
    public const int MelodyBits = 23;
    public const int CardsPlayedTurn = 24;
    public const int AttacksPlayedTurn = 25;
    public const int SkillsPlayedTurn = 26;
    public const int PowersPlayedTurn = 27;
    public const int CardsDrawnTurn = 28;
    public const int EnergySpentTurn = 29;
    public const int StarsGainedTurn = 30;
    public const int HpLossEventsCombat = 31;
}

public static class CardCol
{
    public const int Zone = 0;
    public const int Seat = 1;
    public const int Pos = 2;
    public const int Count = 3;
    public const int CardId = 4;
    public const int UpgradeLevel = 5;
    public const int EnergyCost = 6;
    public const int CostFlags = 7;
    public const int EnergyCostColor = 8;
    public const int StarCost = 9;
    public const int StarCostColor = 10;
    public const int KeywordBits = 11;
    public const int EnchantId = 12;
    public const int EnchantAmount = 13;
    public const int EnchantStatus = 14;
    public const int AfflictionId = 15;
    public const int AfflictionAmount = 16;
    public const int ReplayCount = 17;
    public const int HandFlags = 18;
    public const int UnplayableReason = 19;
    public const int VarOff = 20;
    public const int VarCnt = 21;
    public const int LinkRow = 22;
    public const int Aux = 23;
    public const int SelCount = 24;
}

public static class VarCol
{
    public const int OwnerTable = 0;
    public const int OwnerRow = 1;
    public const int TargetRow = 2;
    public const int VarId = 3;
    public const int Shown = 4;
    public const int Base = 5;
    public const int Enchanted = 6;
    public const int Flags = 7;
}

public static class CreatureCol
{
    public const int Kind = 0;
    public const int Seat = 1;
    public const int Pos = 2;
    public const int ModelId = 3;
    public const int Hp = 4;
    public const int MaxHp = 5;
    public const int HpDisplay = 6;
    public const int Block = 7;
    public const int Alive = 8;
    public const int Hittable = 9;
    public const int SlotId = 10;
    public const int PowerOff = 11;
    public const int PowerCnt = 12;
    public const int IntentOff = 13;
    public const int IntentCnt = 14;
    public const int PoisonNextTurn = 15;
}

public static class PowerCol
{
    public const int OwnerRow = 0;
    public const int PowerId = 1;
    public const int Amount = 2;
    public const int StackType = 3;
    public const int TypeNow = 4;
    public const int ApplierRow = 5;
    public const int VisibleMask = 6;
    public const int VarOff = 7;
    public const int VarCnt = 8;
    public const int Order = 9;
}

public static class IntentCol
{
    public const int OwnerRow = 0;
    public const int Idx = 1;
    public const int IntentType = 2;
    public const int Hits = 3;
    public const int CardCount = 4;
    public const int DmgSeat0 = 5;
    public const int DmgSeat1 = 6;
    public const int DmgSeat2 = 7;
    public const int DmgSeat3 = 8;
    public const int Flags = 9;
}

public static class RelicCol
{
    public const int Seat = 0;
    public const int Zone = 1;
    public const int Pos = 2;
    public const int RelicId = 3;
    public const int Counter = 4;
    public const int Status = 5;
    public const int Flags = 6;
    public const int VarOff = 7;
    public const int VarCnt = 8;
}

public static class PotionCol
{
    public const int Seat = 0;
    public const int Zone = 1;
    public const int Slot = 2;
    public const int PotionId = 3;
    public const int Flags = 4;
    public const int VarOff = 5;
    public const int VarCnt = 6;
}

public static class OrbCol
{
    public const int Seat = 0;
    public const int Pos = 1;
    public const int OrbId = 2;
    public const int Passive = 3;
    public const int Evoke = 4;
}

public static class ArrowCol
{
    public const int Seat = 0;
    public const int Slot = 1;
    public const int Status = 2;
}

public static class MapNodeCol
{
    public const int Row = 0;
    public const int Col = 1;
    public const int PointType = 2;
    public const int State = 3;
    public const int ResolvedRoom = 4;
    public const int Flags = 5;
}

public static class MapEdgeCol
{
    public const int FromNodeRow = 0;
    public const int ToNodeRow = 1;
}

public static class OptionCol
{
    public const int Kind = 0;
    public const int Seat = 1;
    public const int Pos = 2;
    public const int KeyId = 3;
    public const int Flags = 4;
    public const int Price = 5;
    public const int Amount = 6;
    public const int RefTable = 7;
    public const int RefRow = 8;
    public const int Group = 9;
    public const int VarOff = 10;
    public const int VarCnt = 11;
    public const int RefOff = 12;
    public const int RefCnt = 13;
}

public static class RefCol
{
    public const int OwnerTable = 0;
    public const int OwnerRow = 1;
    public const int Category = 2;
    public const int VocabId = 3;
    public const int EntTable = 4;
    public const int EntRow = 5;
}

public static class CellCol
{
    public const int X = 0;
    public const int Y = 1;
    public const int Hidden = 2;
    public const int ItemType = 3;
    public const int ItemGood = 4;
    public const int ItemIdx = 5;
}

public static class ActionCol
{
    public const int Verb = 0;
    public const int Seat = 1;
    public const int SrcTable = 2;
    public const int SrcRow = 3;
    public const int TgtRow = 4;
    public const int Aux = 5;
    public const int Flags = 6;
}

public static class ForecastCol
{
    public const int OwnerRow = 0;
    public const int Idx = 1;
    public const int IntentType = 2;
    public const int Hits = 3;
    public const int CardCount = 4;
    public const int DmgSeat0 = 5;
    public const int DmgSeat1 = 6;
    public const int DmgSeat2 = 7;
    public const int DmgSeat3 = 8;
    public const int Flags = 9;
    public const int Ahead = 10;
    public const int Cand = 11;
    public const int NCand = 12;
    public const int Class = 13;
    public const int Prob = 14;
    public const int MoveOrd = 15;
    public const int ShownOrd = 16;
}

public static class TurnCol
{
    public const int OwnerRow = 0;
    public const int Hp = 1;
    public const int Block = 2;
    public const int Incoming = 3;
    public const int EndBlock = 4;
    public const int EndDmg = 5;
    public const int EndLoss = 6;
    public const int HpLossNow = 7;
    public const int BlockReachable = 8;
    public const int HpLossMin = 9;
    public const int Flags = 10;
}

public static class FoeCol
{
    public const int OwnerRow = 0;
    public const int ToKill = 1;
    public const int DmgReachable = 2;
    public const int IncomingFrom = 3;
    public const int Flags = 4;
}

public static class RouteCol
{
    public const int OwnerRow = 0;
    public const int RowsToBoss = 1;
    public const int RestDist = 2;
    public const int ShopDist = 3;
    public const int ElitesToRest = 4;
    public const int FightsToRest = 5;
    public const int ElitesToBoss = 6;
    public const int FightsToBoss = 7;
    public const int NRest = 8;
    public const int NShop = 9;
    public const int NElite = 10;
    public const int NUnknown = 11;
}

public static class StructRefCol
{
    public const int OwnerTable = 0;
    public const int OwnerRow = 1;
    public const int Role = 2;
    public const int VocabId = 3;
    public const int UpgradeLevel = 4;
    public const int EnchantId = 5;
    public const int Count = 6;
}

public static class PubRunCol
{
    public const int RemovalsUsed = 0;
    public const int NextRemovalPrice = 1;
    public const int ActNormalVisited = 2;
    public const int ActEliteVisited = 3;
    public const int ActWeakPoolLen = 4;
    public const int LastNormalEncounter = 5;
    public const int LastEliteEncounter = 6;
    public const int UnkProbMonster = 7;
    public const int UnkProbElite = 8;
    public const int UnkProbTreasure = 9;
    public const int UnkProbShop = 10;
    public const int UnkProbEvent = 11;
}

public static class PubCardMetaCol
{
    public const int OwnerTable = 0;
    public const int OwnerRow = 1;
    public const int Role = 2;
    public const int CardId = 3;
    public const int UpgradeLevel = 4;
    public const int EnchantId = 5;
    public const int EnchantAmount = 6;
    public const int EnergyCost = 7;
    public const int BaseDamage = 8;
    public const int BaseBlock = 9;
    public const int ReplayCount = 10;
    public const int Flags = 11;
    public const int Count = 12;
}

public static class PubFoePassiveCol
{
    public const int OwnerRow = 0;
    public const int EndTurnPassiveDmg = 1;
    public const int NextTurnStartDmg = 2;
    public const int StuckArrows = 3;
    public const int Flags = 4;
}

public static class PubCardRowExtraCol
{
    public const int OwnerCardRow = 0;
    public const int ReturnsNextTurnCount = 1;
    public const int MadScienceCardType = 2;
    public const int MadScienceRider = 3;
    public const int VariantCount = 4;
    public const int Flags = 5;
}

public static class PubMapNodeOddsCol
{
    public const int OwnerMapNodeRow = 0;
    public const int ProbMonster = 1;
    public const int ProbElite = 2;
    public const int ProbTreasure = 3;
    public const int ProbShop = 4;
    public const int ProbEvent = 5;
    public const int Flags = 6;
}

public static class PubParentMenuCol
{
    public const int ParentKind = 0;
    public const int ItemKind = 1;
    public const int VocabCat = 2;
    public const int VocabId = 3;
    public const int Price = 4;
    public const int Amount = 5;
    public const int Flags = 6;
    public const int SlotPos = 7;
}
