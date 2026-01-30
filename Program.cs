using System.Diagnostics;
using System.Numerics;
using ILGPU;
using Raylib_cs;

public class Program
{
    private const int SCREEN_WIDTH = 1024;
    private const int SCREEN_HEIGHT = 1024;
    private const int SCALE = SCREEN_WIDTH / Game.WIDTH;

    private static Game game = new();
    private static string[] numPool = new string[300];

    static Program()
    {
        for (int i = 0; i < numPool.Length; i++)
            numPool[i] = i.ToString();
    }

    public static void Main(string[] args)
    {
        Color[] colors = new[]
        {
            Color.Blue,
            Color.Green,
            Color.Red,
            Color.Orange,
            Color.Purple,
            Color.Gold,
            Color.Lime,
            Color.Yellow,
        };

        string[] nums = new string[300];
        for (int i = 0; i < nums.Length; i++)
            nums[i] = i.ToString();

        Stopwatch sw = new();

        Raylib.InitWindow(SCREEN_WIDTH, SCREEN_HEIGHT, "Hello world");
        Texture2D texture = Raylib.LoadTexture("./circle.png");
        while (!Raylib.WindowShouldClose())
        {
            Raylib.BeginDrawing();
            Raylib.ClearBackground(Color.Black);

            if (Raylib.IsKeyPressed(KeyboardKey.Space))
                game.RandomizeAttraction();

            sw.Restart();
            game.Update();
            sw.Stop();
            long fps = Math.Clamp(sw.ElapsedMilliseconds, 0, nums.Length - 1);

            sw.Restart();
            foreach (Point point in game.points)
                Raylib.DrawTextureEx(
                    texture,
                    new Vector2(point.x * SCALE, point.y * SCALE),
                    0f,
                    0.5f,
                    colors[point.type]
                );
            sw.Stop();
            long renderTime = Math.Clamp(sw.ElapsedMilliseconds, 0, nums.Length - 1);

            Raylib.DrawText(nums[fps], 20, 20, 30, Color.White);
            Raylib.DrawText(nums[renderTime], 20, 50, 30, Color.White);
            Raylib.EndDrawing();
        }

        game.Dispose();
        Raylib.UnloadTexture(texture);
        Raylib.CloseWindow();
    }
}
