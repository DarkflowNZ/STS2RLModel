using System;
using System.Collections.Generic;
using Godot;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using SpireHost.Driver;

namespace SpireNetMod.Capture;

public enum SpireActionKind
{
    EndTurn,
    PlayCard,
    UsePotion,
    DiscardPotion,
    ChooseMapNode,
    ClaimReward,
    Proceed,
    ChooseRewardCard,
    SkipRewardCards,
    SelectDeckCard,
    ConfirmSelection,
    SkipCardSelection,
    ChooseRestOption,
    ChooseEventOption,
    OpenChest,
    ChooseTreasureRelic,
    OpenShopInventory,
    CloseShopInventory,
    BuyCard,
    BuyRelic,
    BuyPotion,
    RemoveCardAtShop,
}

public sealed class LiveActionBinding
{
    public int Index { get; set; }
    public SpireActionKind Kind { get; init; }
    public int Seat { get; init; }
    public required string Label { get; init; }
    public int OptionIndex { get; init; } = -1;
    public string? OptionId { get; init; }
    public CardModel? Card { get; init; }
    public Creature? Target { get; init; }
    public PotionModel? Potion { get; init; }
    public MapPoint? MapPoint { get; init; }
    public MerchantEntry? ShopEntry { get; init; }
    public object? OwnerReward { get; init; }
    public Node? UiNode { get; init; }
    public Node? TargetUiNode { get; init; }
}

public sealed class LiveFrameSnapshot
{
    public byte[] FrameBytes { get; init; } = Array.Empty<byte>();
    public IReadOnlyList<LiveActionBinding> Bindings { get; init; } = Array.Empty<LiveActionBinding>();
    public string Character { get; init; } = "IRONCLAD";
    public int Seat { get; init; }
    public DecisionKind Kind { get; init; }
}
