using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;
using ILGPU.Algorithms;

public class Game : IDisposable
{
    public const int POINTS_COUNT = 15_000;
    public const int POINT_TYPES = 3;

    public const int WIDTH = 64;
    public const int HEIGHT = 64;

    private const int CHUNK_SIZE = 2;
    private const int CHUNKS_X = WIDTH / CHUNK_SIZE;
    private const int CHUNKS_Y = HEIGHT / CHUNK_SIZE;

    private const float DT = 0.016f;
    private const float BETA = 0.8f;
    private const float FRICT_HALF_TIME = 1.5f;
    private Context ctx;
    private Accelerator acc;

    private MemoryBuffer1D<Point, Stride1D.Dense> mainPoints, swapPoints;
    private MemoryBuffer1D<int, Stride1D.Dense> usedLengths, totalLengths;
    private MemoryBuffer1D<float, Stride1D.Dense> attract;

    private Action<Index1D, CountData> countKernel;
    private Action<Index1D, SweepData> sweepUpKernel, sweepDownKernel;
    private Action<Index1D, SortData> sortKernel;
    private Action<Index1D, MoveData> moveKernel;

    public Point[] points = new Point[POINTS_COUNT];
    public float[] attraction = new float[POINT_TYPES * POINT_TYPES];

    public Game()
    {
        ctx = Context.Create(builder => builder.OpenCL());
        acc = ctx.GetPreferredDevice(preferCPU: false).CreateAccelerator(ctx);

        Console.WriteLine(acc);

        mainPoints = acc.Allocate1D<Point, Stride1D.Dense>(POINTS_COUNT, new Stride1D.Dense());
        swapPoints = acc.Allocate1D<Point, Stride1D.Dense>(POINTS_COUNT, new Stride1D.Dense());
        usedLengths = acc.Allocate1D<int, Stride1D.Dense>(CHUNKS_X * CHUNKS_Y + 1, new Stride1D.Dense());
        totalLengths = acc.Allocate1D<int, Stride1D.Dense>(CHUNKS_X * CHUNKS_Y + 1, new Stride1D.Dense());
        attract = acc.Allocate1D<float, Stride1D.Dense>(POINT_TYPES * POINT_TYPES, new Stride1D.Dense());

        countKernel = acc.LoadAutoGroupedStreamKernel<Index1D, CountData>(CountKernel);
        sweepUpKernel = acc.LoadAutoGroupedStreamKernel<Index1D, SweepData>(SweepUpKernel);
        sweepDownKernel = acc.LoadAutoGroupedStreamKernel<Index1D, SweepData>(SweepDownKernel);
        sortKernel = acc.LoadAutoGroupedStreamKernel<Index1D, SortData>(SortKernel);
        moveKernel = acc.LoadAutoGroupedStreamKernel<Index1D, MoveData>(MoveKernel);

        InitPoints();
        InitLengths();
        RandomizeAttraction();
    }

    public void RandomizeAttraction()
    {
        Random rand = new();
        for (int i = 0; i < attraction.Length; i++)
            attraction[i] = (rand.Next(0, 2) * 2 - 1) * (0.2f + rand.NextSingle() * 0.8f);


        attract.CopyFromCPU(attraction);
    }

    public void Update()
    {
        usedLengths.MemSetToZero();
        totalLengths.MemSet(acc.DefaultStream, 0, 0, 4 * CHUNKS_X * CHUNKS_Y);

        CountData countData = new CountData { points = mainPoints.View, totalLengths = totalLengths.View };
        countKernel(POINTS_COUNT, countData);
        acc.Synchronize();

        int len = CHUNKS_X * CHUNKS_Y;
        for (int step = 2; step <= len; step *= 2)
        {
            SweepData sweepData = new SweepData { totalLengths = totalLengths.View, step = step };
            sweepUpKernel(len / step, sweepData);
            acc.Synchronize();
        }

        for (int step = len; step >= 2; step /= 2)
        {
            SweepData sweepData = new SweepData { totalLengths = totalLengths.View, step = step };
            sweepDownKernel(len / step, sweepData);
            acc.Synchronize();
        }


        SortData sortData = new SortData
        {
            mainPoints = mainPoints.View,
            swapPoints = swapPoints.View,
            usedLengths = usedLengths.View,
            totalLengths = totalLengths.View
        };

        sortKernel(POINTS_COUNT, sortData);
        acc.Synchronize();

        MoveData moveData = new MoveData
        {
            mainPoints = mainPoints.View,
            swapPoints = swapPoints.View,
            totalLengths = totalLengths.View,
            attract = attract.View
        };


        moveKernel(POINTS_COUNT, moveData);
        acc.Synchronize();

        mainPoints.CopyToCPU(points);
    }

    private static void CountKernel(Index1D ind, CountData data)
    {
        (ArrayView<Point> points, ArrayView<int> totalLengths) = data;
        Point point = points[ind];
        int cx = (int)(point.x / CHUNK_SIZE);
        int cy = (int)(point.y / CHUNK_SIZE);
        int ci = cy * CHUNKS_X + cx;
        Atomic.Add(ref totalLengths[ci], 1);
    }

    private static void SweepUpKernel(Index1D ind, SweepData data)
    {
        (ArrayView<int> totalLengths, int step) = data;
        ind = ind * step + step - 1;
        totalLengths[ind] += totalLengths[ind - step / 2];
    }

    private static void SweepDownKernel(Index1D ind, SweepData data)
    {
        (ArrayView<int> totalLengths, int step) = data;
        ind = ind * step + step - 1;

        if (step == totalLengths.Length - 1)
            totalLengths[ind] = 0;

        int temp = totalLengths[ind];
        totalLengths[ind] += totalLengths[ind - step / 2];
        totalLengths[ind - step / 2] = temp;
    }

    private static void SortKernel(Index1D ind, SortData data)
    {
        (ArrayView<Point> mainPoints,
         ArrayView<Point> swapPoints,
         ArrayView<int> usedLengths,
         ArrayView<int> totalLengths) = data;

        Point point = mainPoints[ind];
        int cx = (int)(point.x / CHUNK_SIZE);
        int cy = (int)(point.y / CHUNK_SIZE);
        int ci = cy * CHUNKS_X + cx;
        int swapIndex = totalLengths[ci] + Atomic.Add(ref usedLengths[ci], 1);
        swapPoints[swapIndex] = point;
    }

    private static void MoveKernel(Index1D ind, MoveData data)
    {
        (ArrayView<Point> mainPoints,
         ArrayView<Point> swapPoints,
         ArrayView<int> totalLengths,
         ArrayView<float> attract) = data;

        Point point = swapPoints[ind];

        int cx = (int)(point.x / CHUNK_SIZE);
        int cy = (int)(point.y / CHUNK_SIZE);

        int startX = XMath.Max(cx - 2, 0);
        int endX = XMath.Min(cx + 3, CHUNKS_X);

        int startY = XMath.Max(cy - 2, 0);
        int endY = XMath.Min(cy + 3, CHUNKS_Y);

        float ax = 0, ay = 0;

        for (int ty = startY; ty < endY; ty++)
        {
            for (int tx = startX; tx < endX; tx++)
            {
                int chunkIndex = ty * CHUNKS_X + tx;
                int chunkStart = totalLengths[chunkIndex];
                int chunkEnd = totalLengths[chunkIndex + 1];

                for (int j = chunkStart; j < chunkEnd; j++)
                {
                    Point temp = swapPoints[j];
                    float dx = temp.x - point.x;
                    float dy = temp.y - point.y;

                    float len = dx * dx + dy * dy;
                    if (0.5f * len < 0.05f * 0.05f)
                        continue;

                    len = XMath.Sqrt(len) * 0.5f;

                    float force = 0f;
                    if (len < BETA)
                    {
                        force = len / BETA - 1f;
                        ax += force / len * dx;
                        ay += force / len * dy;
                    }
                    else if (len < 1f)
                    {

                        float attractFactor = attract[point.type * POINT_TYPES + temp.type];
                        force = attractFactor * (1f - XMath.Abs(2f * len - 1f - BETA) / (1f - BETA));
                        ax += force / len * dx;
                        ay += force / len * dy;
                    }
                }
            }
        }

        float frict = XMath.Pow(0.5f, DT / FRICT_HALF_TIME);
        point.vx *= frict;
        point.vy *= frict;

        point.vx += ax * DT;
        point.vy += ay * DT;

        point.x += point.vx * DT;
        point.y += point.vy * DT;

        point.x = (WIDTH + point.x) % WIDTH;
        point.y = (HEIGHT + point.y) % HEIGHT;

        mainPoints[ind] = point;
    }

    private void InitLengths()
    {
        byte a = (byte)((POINTS_COUNT >> 24) & 255);
        byte b = (byte)((POINTS_COUNT >> 16) & 255);
        byte c = (byte)((POINTS_COUNT >> 8) & 255);
        byte d = (byte)((POINTS_COUNT) & 255);

        int offset = CHUNKS_X * CHUNKS_Y;
        totalLengths.MemSet(acc.DefaultStream, a, offset, 4);
        totalLengths.MemSet(acc.DefaultStream, b, offset, 3);
        totalLengths.MemSet(acc.DefaultStream, c, offset, 2);
        totalLengths.MemSet(acc.DefaultStream, d, offset, 1);
    }

    private void InitPoints()
    {
        Random rand = new();
        for (int i = 0; i < POINTS_COUNT; i++)
        {
            float x = rand.NextSingle() * WIDTH;
            float y = rand.NextSingle() * HEIGHT;
            int type = rand.Next(0, POINT_TYPES);
            points[i] = new Point { x = x, y = y, type = type };
        }

        mainPoints.CopyFromCPU(points);
    }

    public void Dispose()
    {
        attract.Dispose();
        totalLengths.Dispose();
        usedLengths.Dispose();
        swapPoints.Dispose();
        mainPoints.Dispose();

        acc.Dispose();
        ctx.Dispose();
    }

    private struct CountData
    {
        public ArrayView<Point> points;
        public ArrayView<int> totalLengths;

        public void Deconstruct(
                out ArrayView<Point> points,
                out ArrayView<int> totalLengths)
        {
            points = this.points;
            totalLengths = this.totalLengths;
        }
    }

    private struct SweepData
    {
        public ArrayView<int> totalLengths;
        public int step;

        public void Deconstruct(
                out ArrayView<int> totalLengths,
                out int step)
        {
            totalLengths = this.totalLengths;
            step = this.step;
        }
    }

    private struct SortData
    {
        public ArrayView<Point> mainPoints, swapPoints;
        public ArrayView<int> usedLengths, totalLengths;

        public void Deconstruct(
                out ArrayView<Point> mainPoints,
                out ArrayView<Point> swapPoints,
                out ArrayView<int> usedLengths,
                out ArrayView<int> totalLengths)
        {
            mainPoints = this.mainPoints;
            swapPoints = this.swapPoints;
            usedLengths = this.usedLengths;
            totalLengths = this.totalLengths;
        }
    }

    private struct MoveData
    {
        public ArrayView<Point> mainPoints, swapPoints;
        public ArrayView<int> totalLengths;
        public ArrayView<float> attract;

        public void Deconstruct(
                out ArrayView<Point> mainPoints,
                out ArrayView<Point> swapPoints,
                out ArrayView<int> totalLengths,
                out ArrayView<float> attract)
        {
            mainPoints = this.mainPoints;
            swapPoints = this.swapPoints;
            totalLengths = this.totalLengths;
            attract = this.attract;
        }
    }
}
