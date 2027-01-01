using System;
using System.Collections.Generic;
using System.Threading;
using Godot;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using SpireNetMod.Runtime;

namespace SpireNetMod.Advisor;

internal sealed class AdvisorHighlighter
{
    private const string LogPrefix = "[SpireNetMod.Highlighter]";
    private static AdvisorHighlighter? _instance;

    private CanvasLayer? _layer;
    private AdvisorOverlayCanvas? _canvas;
    private SceneTree? _tree;
    private readonly List<HighlightItem> _itemsBuffer = new(8);
    private AdvisorSnapshot? _lastBadgeSnap;
    private string[] _cachedBadges = Array.Empty<string>();
    private bool _hadItems;
    private double _pulseTime;

    public static void Install()
    {
        if (_instance != null)
        {
            return;
        }
        _instance = new AdvisorHighlighter();
        _instance.TryBuildOrRetry();
    }

    public static void Uninstall()
    {
        var inst = Interlocked.Exchange(ref _instance, null);
        if (inst == null)
        {
            return;
        }
        if (GameThread.IsCurrentThread)
        {
            inst.TearDown();
        }
        else
        {
            _ = GameThread.InvokeAsync(inst.TearDown);
        }
    }

    private void TryBuildOrRetry()
    {
        var game = NGame.Instance;
        if (game == null || !GodotObject.IsInstanceValid(game))
        {
            _ = RetryLaterAsync();
            return;
        }
        Build(game);
    }

    private async System.Threading.Tasks.Task RetryLaterAsync()
    {
        for (var i = 0; i < 60; i++)
        {
            await GameThread.WaitForNextFrameAsync();
            if (_instance != this)
            {
                return;
            }
            var game = NGame.Instance;
            if (game != null && GodotObject.IsInstanceValid(game))
            {
                Build(game);
                return;
            }
        }
        Log.Warn($"{LogPrefix} Timed out waiting for NGame.Instance.");
    }

    private void Build(NGame game)
    {
        if (_layer != null && GodotObject.IsInstanceValid(_layer))
        {
            return;
        }

        _tree = game.GetTree();
        if (_tree != null)
        {
            _tree.ProcessFrame += OnProcessFrame;
        }

        _layer = new CanvasLayer
        {
            Name = "SpireNetAdvisorLayer",
            Layer = 95,
        };
        game.AddChild(_layer);

        _canvas = new AdvisorOverlayCanvas
        {
            Name = "SpireNetAdvisorCanvas",
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _canvas.SetAnchorsPreset(Control.LayoutPreset.FullRect);
        _layer.AddChild(_canvas);
    }

    private void OnProcessFrame()
    {
        if (_canvas == null || !GodotObject.IsInstanceValid(_canvas))
        {
            return;
        }

        var rt = SpireNetRuntime.Instance;
        var snap = rt.CurrentAdvisorSnapshot;
        if (!rt.ShowHighlights || snap == null || snap.Recommendations.Count == 0)
        {
            if (_hadItems)
            {
                _hadItems = false;
                _canvas.SetItems(Array.Empty<HighlightItem>(), 0f);
            }
            return;
        }

        var recs = snap.Recommendations;
        if (!ReferenceEquals(_lastBadgeSnap, snap))
        {
            _lastBadgeSnap = snap;
            if (_cachedBadges.Length < recs.Count)
            {
                _cachedBadges = new string[recs.Count];
            }
            for (var i = 0; i < recs.Count; i++)
            {
                var r = recs[i];
                _cachedBadges[i] = r.IsTopChoice
                    ? $"#1 {r.Probability * 100f:0}%"
                    : $"#{r.Rank} {r.Probability * 100f:0}%";
            }
        }

        _itemsBuffer.Clear();
        for (var i = 0; i < recs.Count; i++)
        {
            var rec = recs[i];
            if (rec.Binding.UiNode == null)
            {
                if (i == 0)
                {
                    break;
                }
                continue;
            }

            if (!TryGetScreenRect(rec.Binding.UiNode, out var srcRect))
            {
                if (i == 0)
                {
                    _itemsBuffer.Clear();
                    break;
                }
                continue;
            }

            Rect2? targetRect = null;
            if (rec.Binding.TargetUiNode != null && TryGetScreenRect(rec.Binding.TargetUiNode, out var tRect))
            {
                targetRect = tRect;
            }

            _itemsBuffer.Add(new HighlightItem(
                rec.Rank,
                rec.Probability,
                rec.IsTopChoice,
                srcRect,
                targetRect,
                _cachedBadges[i]));
        }

        if (_itemsBuffer.Count == 0)
        {
            if (_hadItems)
            {
                _hadItems = false;
                _canvas.SetItems(Array.Empty<HighlightItem>(), 0f);
            }
            return;
        }

        _pulseTime += _canvas.GetProcessDeltaTime();
        float pulse = 0.5f + 0.5f * (float)Math.Sin(_pulseTime * 4.5);
        _hadItems = true;
        _canvas.SetItems(_itemsBuffer, pulse);
    }

    private static bool TryGetScreenRect(Node? node, out Rect2 rect)
    {
        rect = default;
        if (node == null || !GodotObject.IsInstanceValid(node) || !node.IsInsideTree())
        {
            return false;
        }
        if (node is CanvasItem ci && !ci.IsVisibleInTree())
        {
            return false;
        }

        if (node is NCreature creature && creature.Hitbox != null && GodotObject.IsInstanceValid(creature.Hitbox) && creature.Hitbox.IsInsideTree())
        {
            if (TryGetControlRect(creature.Hitbox, out rect))
            {
                return true;
            }
        }
        else if (node is NMerchantSlot slot && slot.Hitbox != null && GodotObject.IsInstanceValid(slot.Hitbox) && slot.Hitbox.IsInsideTree())
        {
            if (TryGetControlRect(slot.Hitbox, out rect))
            {
                return true;
            }
        }

        if (node is Control ctrl)
        {
            return TryGetControlRect(ctrl, out rect);
        }

        if (node is Node2D n2d)
        {
            var origin = n2d.GetGlobalTransformWithCanvas().Origin;
            rect = new Rect2(origin - new Vector2(32f, 32f), new Vector2(64f, 64f));
            return true;
        }

        return false;
    }

    private static bool TryGetControlRect(Control ctrl, out Rect2 rect)
    {
        rect = default;
        var size = ctrl.Size;
        if (size.X < 4f || size.Y < 4f)
        {
            return false;
        }

        var xform = ctrl.GetGlobalTransformWithCanvas();
        var p0 = xform * Vector2.Zero;
        var p1 = xform * new Vector2(size.X, 0f);
        var p2 = xform * new Vector2(0f, size.Y);
        var p3 = xform * size;

        float minX = Math.Min(Math.Min(p0.X, p1.X), Math.Min(p2.X, p3.X));
        float maxX = Math.Max(Math.Max(p0.X, p1.X), Math.Max(p2.X, p3.X));
        float minY = Math.Min(Math.Min(p0.Y, p1.Y), Math.Min(p2.Y, p3.Y));
        float maxY = Math.Max(Math.Max(p0.Y, p1.Y), Math.Max(p2.Y, p3.Y));

        if (maxX - minX < 4f || maxY - minY < 4f)
        {
            return false;
        }

        rect = new Rect2(minX, minY, maxX - minX, maxY - minY);
        return true;
    }

    private void TearDown()
    {
        if (_tree != null)
        {
            _tree.ProcessFrame -= OnProcessFrame;
            _tree = null;
        }
        if (_layer != null && GodotObject.IsInstanceValid(_layer))
        {
            _layer.QueueFree();
        }
        _layer = null;
        _canvas = null;
        _hadItems = false;
    }

    private readonly struct HighlightItem
    {
        public readonly int Rank;
        public readonly float Probability;
        public readonly bool IsTopChoice;
        public readonly Rect2 SourceRect;
        public readonly Rect2? TargetRect;
        public readonly string BadgeText;

        public HighlightItem(int rank, float probability, bool isTopChoice, Rect2 sourceRect, Rect2? targetRect, string badgeText)
        {
            Rank = rank;
            Probability = probability;
            IsTopChoice = isTopChoice;
            SourceRect = sourceRect;
            TargetRect = targetRect;
            BadgeText = badgeText;
        }
    }

    private sealed class AdvisorOverlayCanvas : Control
    {
        private static readonly Color GoldBase = new(1.0f, 0.82f, 0.22f, 1.0f);
        private static readonly Color CyanBase = new(0.32f, 0.78f, 1.0f, 0.75f);
        private static readonly Color BadgeBg = new(0.06f, 0.08f, 0.12f, 0.90f);

        private readonly Vector2[] _arrowPts = new Vector2[3];
        private readonly Color[] _arrowCols = new Color[3];
        private IReadOnlyList<HighlightItem> _items = Array.Empty<HighlightItem>();
        private float _pulse;

        public void SetItems(IReadOnlyList<HighlightItem> items, float pulse)
        {
            _items = items;
            _pulse = pulse;
            QueueRedraw();
        }

        public override void _Draw()
        {
            if (_items.Count == 0)
            {
                return;
            }

            var font = ThemeDB.FallbackFont;
            for (var i = _items.Count - 1; i >= 0; i--)
            {
                DrawItem(_items[i], font);
            }
        }

        private void DrawItem(in HighlightItem item, Font? font)
        {
            if (item.IsTopChoice)
            {
                float alpha = 0.72f + 0.28f * _pulse;
                var border = new Color(GoldBase.R, GoldBase.G, GoldBase.B, alpha);
                var glow = new Color(GoldBase.R, GoldBase.G, GoldBase.B, 0.20f + 0.14f * _pulse);
                var fill = new Color(GoldBase.R, GoldBase.G, GoldBase.B, 0.08f + 0.05f * _pulse);

                DrawRect(item.SourceRect, fill, filled: true);
                DrawRect(item.SourceRect.Grow(4f), glow, filled: false, width: 6f);
                DrawRect(item.SourceRect.Grow(1f), border, filled: false, width: 3f);

                if (item.TargetRect.HasValue)
                {
                    var t = item.TargetRect.Value;
                    DrawConnector(
                        new Vector2(item.SourceRect.GetCenter().X, item.SourceRect.Position.Y),
                        t.GetCenter(),
                        border,
                        3f);
                    DrawRect(t.Grow(3f), glow, filled: false, width: 5f);
                    DrawRect(t, border, filled: false, width: 3f);
                }

                DrawBadge(font, item.SourceRect.Position, item.BadgeText, border, 13);
            }
            else
            {
                var border = CyanBase;
                var fill = new Color(CyanBase.R, CyanBase.G, CyanBase.B, 0.05f);

                DrawRect(item.SourceRect, fill, filled: true);
                DrawRect(item.SourceRect, border, filled: false, width: 2f);

                if (item.TargetRect.HasValue)
                {
                    var t = item.TargetRect.Value;
                    var lineCol = new Color(CyanBase.R, CyanBase.G, CyanBase.B, 0.55f);
                    DrawConnector(
                        new Vector2(item.SourceRect.GetCenter().X, item.SourceRect.Position.Y),
                        t.GetCenter(),
                        lineCol,
                        2f);
                    DrawRect(t, lineCol, filled: false, width: 2f);
                }

                DrawBadge(font, item.SourceRect.Position, item.BadgeText, border, 11);
            }
        }

        private void DrawConnector(Vector2 from, Vector2 to, Color color, float width)
        {
            var dir = to - from;
            float len = dir.Length();
            if (len < 12f)
            {
                return;
            }
            var unit = dir / len;
            DrawLine(from, to, color, width, antialiased: true);

            float headLen = Math.Min(14f, len * 0.35f);
            var perp = new Vector2(-unit.Y, unit.X);
            _arrowPts[0] = to;
            _arrowPts[1] = to - unit * headLen + perp * (headLen * 0.55f);
            _arrowPts[2] = to - unit * headLen - perp * (headLen * 0.55f);
            _arrowCols[0] = color;
            _arrowCols[1] = color;
            _arrowCols[2] = color;
            DrawPolygon(_arrowPts, _arrowCols);
        }

        private void DrawBadge(Font? font, Vector2 anchor, string text, Color borderColor, int fontSize)
        {
            if (font == null)
            {
                return;
            }

            var textSize = font.GetStringSize(text, HorizontalAlignment.Left, -1f, fontSize);
            float padX = 6f;
            float padY = 3f;
            float w = textSize.X + padX * 2f;
            float h = textSize.Y + padY * 2f;
            float bx = anchor.X;
            float by = Math.Max(4f, anchor.Y - h - 2f);
            var rect = new Rect2(bx, by, w, h);

            DrawRect(rect, BadgeBg, filled: true);
            DrawRect(rect, borderColor, filled: false, width: 1.5f);
            DrawString(
                font,
                new Vector2(bx + padX, by + padY + font.GetAscent(fontSize)),
                text,
                HorizontalAlignment.Left,
                -1f,
                fontSize,
                borderColor);
        }
    }
}
