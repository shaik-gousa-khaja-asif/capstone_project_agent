# Specora eval agent — start here

Everything is configured already. There is nothing to install — not even
Node. Open a terminal in *this* folder.

## 1. Before you start

Type commands exactly as shown, including the leading `.\`. PowerShell
does not run a program from the current folder without it.

The first time you run the agent, Windows may show **"Windows protected your
PC"**. Click **More info**, then **Run anyway**.

## 2. Start your own API

Your service should be listening on **http://localhost:8080**. On a different
port, add `--port <yours>` to any command below.

## 3. Run the visible tests

```
.\specora-eval.exe
```

The first run opens your browser to sign in with your Persistent account. You
stay signed in afterwards.

## 4. Submit

```
.\specora-eval.exe submit
```

**You get five submissions per problem.** The attempt is spent the moment the
run starts — pressing Ctrl-C does not give it back. Get the visible tests
passing first.

## Other commands

```
.\specora-eval.exe work       what you are assigned, and attempts left
.\specora-eval.exe login      sign in now
.\specora-eval.exe logout     forget the cached credential
.\specora-eval.exe version    which agent build this is
```

## Notes for this build

- Specora is at **https://sp-a55c421db39d4ab9a6e105fde991a057.ecs.ap-south-1.on.aws**. You must be on the corporate network to
  reach it.
- Sign-in needs a browser on this machine. It will not work over SSH, in a
  bare container, or in CI.
- Use this program as delivered. A modified or outdated copy is refused by
  Specora — if you are told your agent is out of date, ask your contest
  requester for the current download.

Agent version 0.4.0 (win-x64).
