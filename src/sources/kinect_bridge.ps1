param([switch]$VerticalSweep, [int]$FramesPerPose = 5, [string]$StationTilts,
      [int]$SettleMs = 3000)
$ErrorActionPreference = 'Stop'
$sdk = Join-Path ${env:ProgramFiles} 'Microsoft SDKs/Kinect/v1.8/Assemblies/Microsoft.Kinect.dll'
Add-Type -Path $sdk
Add-Type -ReferencedAssemblies $sdk -TypeDefinition @"
using System;
using System.IO;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using Microsoft.Kinect;
public static class KinectBridge {
    private static void Move(KinectSensor sensor, int angle, int settleMs, Stopwatch clock,
                             ref long lastMove, ref int moves) {
        if (sensor.ElevationAngle != angle) {
            long elapsed = clock.ElapsedMilliseconds - lastMove;
            if (moves == 15 && elapsed < 20000) {
                Console.Error.WriteLine("Motor Kinect: pausa de enfriamiento.");
                Thread.Sleep((int)(20000 - elapsed));
                elapsed = clock.ElapsedMilliseconds - lastMove;
            }
            if (elapsed >= 20000) moves = 0;
            if (elapsed < 1100) Thread.Sleep((int)(1100 - elapsed));
            sensor.ElevationAngle = angle;
            lastMove = clock.ElapsedMilliseconds;
            moves++;
        }
        Thread.Sleep(settleMs);
    }

    public static void Run(bool sweep, int framesPerPose, string stationTilts, int settleMs) {
        bool stations = !String.IsNullOrEmpty(stationTilts);
        KinectSensor sensor = null;
        foreach (KinectSensor candidate in KinectSensor.KinectSensors)
            if (candidate.Status == KinectStatus.Connected) { sensor = candidate; break; }
        if (sensor == null) throw new IOException("Kinect v1 no conectado.");
        const int n = 640 * 480;
        var depth = new DepthImagePixel[n];
        var color = new byte[n * 4];
        var map = new ColorImagePoint[n];
        var mm = new short[n];
        var coordinates = new short[n * 2];
        var skeleton = new SkeletonPoint[n];
        var xyz = new float[n * 3];
        var packet = new byte[n * 22 + (stations ? 8 : sweep ? 4 : 0)];
        var output = Console.OpenStandardOutput();
        var df = DepthImageFormat.Resolution640x480Fps30;
        var cf = ColorImageFormat.RgbResolution640x480Fps30;
        sensor.DepthStream.Enable(df);
        sensor.ColorStream.Enable(cf);
        var ready = new AutoResetEvent(false);
        var gate = new object();
        var waitingDepth = new DepthImagePixel[n];
        var waitingColor = new byte[n * 4];
        int depthFrames = 0, colorFrames = 0, produced = 0, consumed = 0;
        EventHandler<AllFramesReadyEventArgs> receive = (sender, args) => {
            using (var d = args.OpenDepthImageFrame())
            using (var c = args.OpenColorImageFrame()) {
                if (d != null) Interlocked.Increment(ref depthFrames);
                if (c != null) Interlocked.Increment(ref colorFrames);
                if (d == null || c == null) return;
                lock (gate) {
                    d.CopyDepthImagePixelDataTo(waitingDepth);
                    c.CopyPixelDataTo(waitingColor);
                    produced++;
                    ready.Set();
                }
            }
        };
        sensor.AllFramesReady += receive;
        int? initialAngle = null;
        try {
            try { sensor.Start(); }
            catch (Exception error) { throw new IOException("KinectSensor.Start: " + error.Message, error); }
            var mapper = sensor.CoordinateMapper;
            var centerPixel = mapper.MapSkeletonPointToDepthPoint(new SkeletonPoint { Z = 2 }, df);
            var directionPixel = mapper.MapSkeletonPointToDepthPoint(
                new SkeletonPoint { X = 0.2f, Y = 0.2f, Z = 2 }, df);
            int signX = Math.Sign(directionPixel.X - centerPixel.X);
            int signY = Math.Sign(directionPixel.Y - centerPixel.Y);
            if (signX == 0 || signY == 0) throw new IOException("Ejes de profundidad inválidos.");
            int[] angles = { 0 };
            if (stations) {
                angles = stationTilts.Split(',').Select(Int32.Parse).ToArray();
                if (angles.Length == 0 || angles[0] <= sensor.MinElevationAngle ||
                    angles[angles.Length-1] > sensor.MaxElevationAngle ||
                    !angles.SequenceEqual(angles.Distinct().OrderBy(a => a)) ||
                    framesPerPose < 1 || settleMs < 0)
                    throw new ArgumentException("Inclinaciones de estación fuera del rango ascendente del SDK.");
            } else if (sweep) {
                initialAngle = sensor.ElevationAngle;
                int center = Math.Max(-10, Math.Min(10, initialAngle.Value));
                angles = new[] { center + 14, center, center - 14 };
            }
            var clock = Stopwatch.StartNew();
            long lastMove = -20000;
            int moves = 0;
            do {
              if (stations) {
                  string command = Console.ReadLine();
                  if (command == null || command == "stop") break;
                  if (command != "station") throw new IOException("Comando de estación desconocido.");
                  Move(sensor, Math.Max(sensor.MinElevationAngle, angles[0] - 3), settleMs,
                       clock, ref lastMove, ref moves);
              }
              int pose = 0, saved = 0, actualAngle = 0;
              bool move = sweep || stations;
              while (pose < angles.Length) {
                if (move) {
                    Move(sensor, angles[pose], stations ? settleMs : 1500, clock, ref lastMove, ref moves);
                    actualAngle = sensor.ElevationAngle;
                    lock (gate) { consumed = produced; }
                    move = false;
                }
                if (!ready.WaitOne(6500))
                    throw new IOException(String.Format("Sin pares RGB-D desde AllFramesReady. Eventos profundidad={0}, color={1}.", depthFrames, colorFrames));
                lock (gate) {
                    if (consumed == produced) continue;
                    consumed = produced;
                    Array.Copy(waitingDepth, depth, n);
                    Array.Copy(waitingColor, color, n*4);
                }
                mapper.MapDepthFrameToColorFrame(df, depth, cf, map);
                mapper.MapDepthFrameToSkeletonFrame(df, depth, skeleton);
                for (int i = 0; i < n; i++) {
                    mm[i] = (short)depth[i].Depth;
                    coordinates[i * 2] = (short)(map[i].X >= 0 && map[i].X < 640 ? map[i].X : -1);
                    coordinates[i * 2 + 1] = (short)(map[i].Y >= 0 && map[i].Y < 480 ? map[i].Y : -1);
                    xyz[i * 3] = signX * skeleton[i].X;
                    xyz[i * 3 + 1] = signY * skeleton[i].Y;
                    xyz[i * 3 + 2] = skeleton[i].Z;
                }
                Buffer.BlockCopy(mm, 0, packet, 0, n * 2);
                Buffer.BlockCopy(color, 0, packet, n * 2, n * 4);
                Buffer.BlockCopy(coordinates, 0, packet, n * 6, n * 4);
                Buffer.BlockCopy(xyz, 0, packet, n * 10, n * 12);
                if (sweep) Buffer.BlockCopy(BitConverter.GetBytes(angles[pose]), 0, packet, n*22, 4);
                if (stations) {
                    Buffer.BlockCopy(BitConverter.GetBytes(angles[pose]), 0, packet, n*22, 4);
                    Buffer.BlockCopy(BitConverter.GetBytes(actualAngle), 0, packet, n*22+4, 4);
                }
                output.Write(packet, 0, packet.Length);
                output.Flush();
                if ((sweep || stations) && ++saved >= framesPerPose) {
                    saved = 0;
                    pose++;
                    move = pose < angles.Length;
                }
              }
            } while (stations);
        } finally {
            sensor.AllFramesReady -= receive;
            if (initialAngle.HasValue && sensor.IsRunning) {
                try { sensor.ElevationAngle = initialAngle.Value; }
                catch (Exception error) { Console.Error.WriteLine("Restaurar inclinacion: " + error.Message); }
            }
            if (sensor.IsRunning) sensor.Stop();
            ready.Dispose();
        }
    }
}
"@
[KinectBridge]::Run($VerticalSweep.IsPresent, $FramesPerPose, $StationTilts, $SettleMs)
