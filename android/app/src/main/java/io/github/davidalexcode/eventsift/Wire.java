package io.github.davidalexcode.eventsift;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.SecureRandom;
import java.util.Arrays;
import java.util.Locale;
import javax.crypto.Cipher;
import javax.crypto.Mac;
import javax.crypto.SecretKeyFactory;
import javax.crypto.spec.GCMParameterSpec;
import javax.crypto.spec.PBEKeySpec;
import javax.crypto.spec.SecretKeySpec;

/** 和电脑通信的格式与加密，对应电脑端的 phone.py。不引用安卓的类，所以能在电脑上直接测试。 */
final class Wire {
    static final int PORT = 47815;
    static final byte PAIR = 1, EVENTS = 2;
    static final int WRONG_CODE = 1, NO_CODE = 2, UNKNOWN = 3;
    static final int CODE_LENGTH = 12;

    private static final byte VERSION = 1, FAILED = (byte) 0xFF;
    private static final int ROUNDS = 200_000, MAX_ANSWER = 4096;
    private static final SecureRandom RANDOM = new SecureRandom();

    /** 电脑明确拒绝了。这个回答没有加密，只能拿来显示。 */
    static final class Refused extends IOException {
        final int code;

        Refused(int code) {
            super("refused " + code);
            this.code = code;
        }
    }

    private Wire() {}

    static byte[] random(int size) {
        byte[] b = new byte[size];
        RANDOM.nextBytes(b);
        return b;
    }

    /** 去掉分隔符，字母变大写。 */
    static String tidy(String code) {
        return code.toUpperCase(Locale.ROOT).replaceAll("[^2-9A-HJ-NP-Z]", "");
    }

    static byte[] codeSecret(String code, byte[] salt) throws GeneralSecurityException {
        PBEKeySpec spec = new PBEKeySpec(tidy(code).toCharArray(), salt, ROUNDS, 256);
        return SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256").generateSecret(spec).getEncoded();
    }

    static InetSocketAddress address(String text) {
        String host = text.trim().replace('：', ':').replace('。', '.');
        int port = PORT, colon = host.lastIndexOf(':');
        if (colon >= 0) {
            port = Integer.parseInt(host.substring(colon + 1));
            host = host.substring(0, colon);
        }
        if (host.isEmpty() || port < 1 || port > 65535) throw new IllegalArgumentException(text);
        return InetSocketAddress.createUnresolved(host, port);
    }

    /** 一问一答。socket 要已经连上；返回解密后的回答，验证不过就抛异常。 */
    static byte[] ask(Socket socket, byte kind, byte[] id, byte[] secret, byte[] data) throws IOException, GeneralSecurityException {
        byte[] nonce = random(12);
        byte[] head = ByteBuffer.allocate(18).put(VERSION).put(kind).put(id).array();
        byte[] sealed = aes(Cipher.ENCRYPT_MODE, subkey(secret, "ask"), nonce, head).doFinal(data);
        byte[] asked = ByteBuffer.allocate(30 + sealed.length).put(head).put(nonce).put(sealed).array();

        DataOutputStream out = new DataOutputStream(socket.getOutputStream());
        out.write(ByteBuffer.allocate(4 + asked.length).putInt(asked.length).put(asked).array());
        out.flush();

        DataInputStream in = new DataInputStream(socket.getInputStream());
        int size = in.readInt();
        if (size < 3 || size > MAX_ANSWER) throw new IOException("bad answer");
        byte[] answer = new byte[size];
        in.readFully(answer);
        if (answer[0] == VERSION && answer[1] == FAILED) throw new Refused(answer[2]);
        if (size < 30 || answer[0] != VERSION || answer[1] != kind) throw new IOException("bad answer");
        byte[] back = Arrays.copyOfRange(answer, 2, 14);
        return aes(Cipher.DECRYPT_MODE, subkey(secret, "answer"), back, Arrays.copyOf(asked, 30)).doFinal(answer, 14, size - 14);
    }

    private static byte[] subkey(byte[] secret, String use) throws GeneralSecurityException {
        Mac mac = Mac.getInstance("HmacSHA256");
        mac.init(new SecretKeySpec(secret, "HmacSHA256"));
        return mac.doFinal(("eventsift phone 1 " + use).getBytes(StandardCharsets.UTF_8));
    }

    private static Cipher aes(int mode, byte[] key, byte[] nonce, byte[] head) throws GeneralSecurityException {
        Cipher c = Cipher.getInstance("AES/GCM/NoPadding");
        c.init(mode, new SecretKeySpec(key, "AES"), new GCMParameterSpec(128, nonce));
        c.updateAAD(head);
        return c;
    }
}
